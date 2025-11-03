"""
FastAPI Application for GAN-based MNIST Digit Generation
Provides endpoints for generating handwritten digits using trained GAN
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional
import torch
import numpy as np
from PIL import Image
import io
import base64
from .gan_model import get_gan_models

# Initialize FastAPI app
app = FastAPI(
    title="GAN MNIST Digit Generator API",
    description="API for generating handwritten digits using a GAN trained on MNIST",
    version="1.0.0"
)

# Global variables for model
generator = None
device = None
NOISE_DIM = 100


# Response models
class GenerationResponse(BaseModel):
    """Response model for digit generation"""
    num_images: int
    images_base64: List[str]
    message: str


class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str
    model_loaded: bool
    device: str
    noise_dimension: int


class ModelInfoResponse(BaseModel):
    """Response model for model information"""
    model_type: str
    architecture: str
    input_shape: str
    output_shape: str
    noise_dimension: int
    trainable_parameters: int


def load_model():
    """Load the trained GAN Generator model"""
    global generator, device
    
    # Detect device: MPS for Apple Silicon, CUDA for NVIDIA, CPU as fallback
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    
    # Load the trained generator
    try:
        generator, _ = get_gan_models(
            noise_dim=NOISE_DIM,
            pretrained_generator_path="generator_mnist.pth"
        )
        generator = generator.to(device)
        generator.eval()
        print("Generator model loaded successfully!")
    except FileNotFoundError:
        print("WARNING: Generator weights file not found. Model needs to be trained first.")
        print("Run: python train_gan.py")
        generator = None
    except Exception as e:
        print(f"Error loading generator: {e}")
        generator = None


# Load model on startup
@app.on_event("startup")
async def startup_event():
    """Load model when the application starts"""
    load_model()


@app.get("/", response_model=HealthResponse)
async def root():
    """
    Root endpoint - Health check and API information
    
    Returns:
        API status and model information
    """
    return HealthResponse(
        status="running",
        model_loaded=generator is not None,
        device=str(device) if device else "unknown",
        noise_dimension=NOISE_DIM
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint
    
    Returns:
        System health status
    """
    return HealthResponse(
        status="healthy" if generator is not None else "model_not_loaded",
        model_loaded=generator is not None,
        device=str(device) if device else "unknown",
        noise_dimension=NOISE_DIM
    )


@app.get("/model_info", response_model=ModelInfoResponse)
async def get_model_info():
    """
    Get information about the GAN model architecture
    
    Returns:
        Model architecture details
    """
    if generator is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first by running: python train_gan.py"
        )
    
    # Count parameters
    num_params = sum(p.numel() for p in generator.parameters() if p.requires_grad)
    
    return ModelInfoResponse(
        model_type="GAN Generator",
        architecture="FC → ConvTranspose2D (128→64) → ConvTranspose2D (64→1)",
        input_shape=f"({NOISE_DIM},)",
        output_shape="(1, 28, 28)",
        noise_dimension=NOISE_DIM,
        trainable_parameters=num_params
    )


@app.post("/generate", response_model=GenerationResponse)
async def generate_digits(
    num_images: int = Query(default=1, ge=1, le=64, description="Number of digits to generate (1-64)")
):
    """
    Generate handwritten digits using the trained GAN
    
    Args:
        num_images: Number of digits to generate (1-64)
        
    Returns:
        Generated digit images in base64 format
        
    Raises:
        HTTPException: If model not loaded or invalid parameters
    """
    # Check if model is loaded
    if generator is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first by running: python train_gan.py"
        )
    
    try:
        # Generate random noise
        noise = torch.randn(num_images, NOISE_DIM).to(device)
        
        # Generate images
        with torch.no_grad():
            fake_images = generator(noise)
        
        # Convert to numpy and denormalize from [-1, 1] to [0, 255]
        fake_images = fake_images.cpu().numpy()
        fake_images = ((fake_images + 1) * 127.5).astype(np.uint8)
        
        # Convert images to base64
        images_base64 = []
        for i in range(num_images):
            # Create PIL Image
            img = Image.fromarray(fake_images[i, 0], mode='L')
            
            # Convert to base64
            buffered = io.BytesIO()
            img.save(buffered, format="PNG")
            img_str = base64.b64encode(buffered.getvalue()).decode()
            images_base64.append(img_str)
        
        return GenerationResponse(
            num_images=num_images,
            images_base64=images_base64,
            message=f"Successfully generated {num_images} digit(s)"
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error generating images: {str(e)}"
        )


@app.get("/generate_image")
async def generate_single_image():
    """
    Generate a single digit image and return it directly
    
    Returns:
        PNG image of generated digit
    """
    if generator is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first."
        )
    
    try:
        # Generate random noise
        noise = torch.randn(1, NOISE_DIM).to(device)
        
        # Generate image
        with torch.no_grad():
            fake_image = generator(noise)
        
        # Convert to numpy and denormalize
        fake_image = fake_image.cpu().numpy()[0, 0]
        fake_image = ((fake_image + 1) * 127.5).astype(np.uint8)
        
        # Create PIL Image
        img = Image.fromarray(fake_image, mode='L')
        
        # Convert to bytes
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='PNG')
        img_bytes.seek(0)
        
        return StreamingResponse(img_bytes, media_type="image/png")
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error generating image: {str(e)}"
        )


@app.post("/generate_grid")
async def generate_grid(
    rows: int = Query(default=4, ge=1, le=8, description="Number of rows"),
    cols: int = Query(default=4, ge=1, le=8, description="Number of columns")
):
    """
    Generate a grid of digit images
    
    Args:
        rows: Number of rows in the grid (1-8)
        cols: Number of columns in the grid (1-8)
        
    Returns:
        PNG image with grid of generated digits
    """
    if generator is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first."
        )
    
    try:
        num_images = rows * cols
        
        # Generate random noise
        noise = torch.randn(num_images, NOISE_DIM).to(device)
        
        # Generate images
        with torch.no_grad():
            fake_images = generator(noise)
        
        # Convert to numpy and denormalize
        fake_images = fake_images.cpu().numpy()
        fake_images = ((fake_images + 1) * 127.5).astype(np.uint8)
        
        # Create grid image
        img_height, img_width = 28, 28
        grid_height = rows * img_height
        grid_width = cols * img_width
        grid = np.zeros((grid_height, grid_width), dtype=np.uint8)
        
        for idx in range(num_images):
            row = idx // cols
            col = idx % cols
            grid[row*img_height:(row+1)*img_height, 
                 col*img_width:(col+1)*img_width] = fake_images[idx, 0]
        
        # Create PIL Image
        img = Image.fromarray(grid, mode='L')
        
        # Convert to bytes
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='PNG')
        img_bytes.seek(0)
        
        return StreamingResponse(img_bytes, media_type="image/png")
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error generating grid: {str(e)}"
        )


@app.post("/reload_model")
async def reload_model():
    """
    Reload the model (useful after retraining)
    
    Returns:
        Status of model reload operation
    """
    try:
        load_model()
        return {
            "status": "success",
            "message": "Model reloaded successfully",
            "model_loaded": generator is not None
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error reloading model: {str(e)}"
        )


@app.get("/random_seed")
async def set_random_seed(seed: int = Query(description="Random seed for reproducible generation")):
    """
    Set random seed for reproducible generation
    
    Args:
        seed: Random seed value
        
    Returns:
        Confirmation message
    """
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
        np.random.seed(seed)
        
        return {
            "status": "success",
            "message": f"Random seed set to {seed}",
            "seed": seed
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error setting seed: {str(e)}"
        )

