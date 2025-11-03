# GAN MNIST Digit Generator API

**Assignment 3** - Generative Adversarial Network for MNIST Handwritten Digit Generation

**Author**: Michael Yin  
**Course**: Columbia University SPS GenAI  
**Date**: November 2025

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [API Usage](#-api-usage)
- [Docker Deployment](#-docker-deployment)
- [Testing](#-testing)
- [Test Results](#-test-results)
- [Training Details](#-training-details)
- [Troubleshooting](#-troubleshooting)

---

## 🎯 Project Overview

This project implements a **Generative Adversarial Network (GAN)** using PyTorch to generate handwritten digits similar to those in the MNIST dataset. The trained GAN model is exposed through a **FastAPI-based REST API**, containerized with Docker for easy deployment.

### Assignment Requirements

✅ **Part 1**: GAN Architecture Implementation  
✅ **Part 2**: MNIST Training & API Integration  
✅ **Part 3**: Complete Project Structure with Docker

---

## 🏗️ Architecture

### Generator Network

```
Input: Noise vector (100,)
    ↓
Fully Connected: 100 → 6,272 (7×7×128)
    ↓
Reshape: → (128, 7, 7)
    ↓
ConvTranspose2D: 128 → 64, kernel 4, stride 2, padding 1 → (64, 14, 14)
    ↓
BatchNorm2D + ReLU
    ↓
ConvTranspose2D: 64 → 1, kernel 4, stride 2, padding 1 → (1, 28, 28)
    ↓
Tanh Activation
    ↓
Output: Generated Image (1, 28, 28)
```

**Parameters**: 765,761

### Discriminator Network

```
Input: Image (1, 28, 28)
    ↓
Conv2D: 1 → 64, kernel 4, stride 2, padding 1 → (64, 14, 14)
    ↓
LeakyReLU(0.2)
    ↓
Conv2D: 64 → 128, kernel 4, stride 2, padding 1 → (128, 7, 7)
    ↓
BatchNorm2D + LeakyReLU(0.2)
    ↓
Flatten: → (6,272)
    ↓
Linear: 6,272 → 1
    ↓
Output: Real/Fake Logit
```

**Parameters**: 138,625

---

## 📁 Project Structure

```
assignment_3_github_submission/
├── app/
│   ├── __init__.py          # Package initialization
│   ├── gan_model.py         # GAN architecture (Generator & Discriminator)
│   └── main.py              # FastAPI application
├── train_gan.py             # Training script for MNIST
├── test_api.py              # Comprehensive API testing
├── use_api_simple.py        # Simple API usage example
├── start_api.sh             # Convenience startup script
├── pyproject.toml           # Project dependencies (uv)
├── requirements.txt         # Alternative pip requirements
├── Dockerfile               # Docker image configuration
├── docker-compose.yml       # Docker Compose orchestration
├── .gitignore               # Git ignore rules
├── .dockerignore            # Docker ignore rules
├── FILE_STRUCTURE.txt       # Project structure details
└── README.md                # This file
```

---

## 💻 Installation

### Prerequisites

- Python 3.12+
- pip or uv (recommended)
- Docker (optional, for containerization)
- Mac M3 Pro / GPU / CPU

### Method 1: Using uv (Recommended)

```bash
# Install uv
pip install uv

# Install dependencies
uv sync
```

### Method 2: Using pip

```bash
pip install -r requirements.txt
```

### Dependencies

- `fastapi>=0.104.0` - Web framework
- `uvicorn[standard]>=0.24.0` - ASGI server
- `torch>=2.0.0` - Deep learning framework
- `torchvision>=0.15.0` - Computer vision utilities
- `pillow>=10.0.0` - Image processing
- `numpy>=1.24.0` - Numerical computing
- `matplotlib>=3.7.0` - Visualization (for training)
- `python-multipart>=0.0.6` - File uploads

---

## 🚀 Quick Start

### Step 1: Train the Model

```bash
python train_gan.py
```

**Training Configuration:**
- Dataset: MNIST (60,000 training images)
- Batch Size: 128
- Epochs: 10
- Learning Rate: 0.0002
- Noise Dimension: 100
- Device: Auto-detect (MPS/CUDA/CPU)

**Training Time:**
- CPU: ~5-8 minutes
- Mac M3 Pro (MPS): ~1-2 minutes
- NVIDIA GPU (CUDA): ~1-2 minutes

**Output Files:**
- `generator_mnist.pth` - Trained generator weights (~3MB)
- `discriminator_mnist.pth` - Trained discriminator weights (~500KB)
- `generated_samples/` - Sample images per epoch
- `training_losses.png` - Training loss curves

### Step 2: Start the API

**Option A: Using startup script**
```bash
chmod +x start_api.sh
./start_api.sh
```

**Option B: Manual start**
```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

**Option C: Production mode**
```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

The API will be available at: **http://localhost:8000**

### Step 3: Test the API

```bash
# Run comprehensive tests
python test_api.py

# Or try simple example
python use_api_simple.py
```

---

## 🌐 API Usage

### Interactive Documentation (Easiest!)

Open in browser: **http://localhost:8000/docs**

This provides a Swagger UI where you can:
- View all available endpoints
- Test each endpoint interactively
- See request/response schemas
- Download generated images directly

### Available Endpoints

| Endpoint | Method | Parameters | Description |
|----------|--------|------------|-------------|
| `/` | GET | - | Root health check |
| `/health` | GET | - | Detailed health status |
| `/model_info` | GET | - | Model architecture details |
| `/generate` | POST | `num_images` (1-64) | Generate multiple digits (base64) |
| `/generate_image` | GET | - | Generate single digit (PNG) |
| `/generate_grid` | POST | `rows` (1-8), `cols` (1-8) | Generate grid of digits (PNG) |
| `/random_seed` | GET | `seed` (int) | Set random seed |
| `/reload_model` | POST | - | Reload trained model |

### Quick Examples

#### 1. Generate a Single Digit

```bash
curl "http://localhost:8000/generate_image" --output digit.png
open digit.png  # Mac
```

#### 2. Generate a 4×4 Grid

```bash
curl -X POST "http://localhost:8000/generate_grid?rows=4&cols=4" --output grid.png
```

#### 3. Generate Multiple Digits (JSON)

```bash
curl -X POST "http://localhost:8000/generate?num_images=5" | jq
```

#### 4. Check API Health

```bash
curl "http://localhost:8000/health" | jq
```

Expected response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "mps",
  "noise_dimension": 100
}
```

#### 5. Get Model Information

```bash
curl "http://localhost:8000/model_info" | jq
```

### Python Usage Example

```python
import requests
from PIL import Image
import io

BASE_URL = "http://localhost:8000"

# Check health
health = requests.get(f"{BASE_URL}/health").json()
print(f"Status: {health['status']}")

# Generate single image
response = requests.get(f"{BASE_URL}/generate_image")
img = Image.open(io.BytesIO(response.content))
img.save("my_digit.png")
img.show()

# Generate grid
response = requests.post(f"{BASE_URL}/generate_grid?rows=3&cols=3")
grid = Image.open(io.BytesIO(response.content))
grid.save("grid_3x3.png")
```

---

## 🐳 Docker Deployment

### Prerequisites

- Docker Desktop installed and running
- Trained model file (`generator_mnist.pth`)

### Method 1: Docker Compose (Recommended)

```bash
# 1. Train model locally first
python train_gan.py

# 2. Start with Docker Compose
docker-compose up --build

# 3. Access API at http://localhost:8000
```

### Method 2: Dockerfile

```bash
# Build image
docker build -t gan-mnist-api .

# Run container
docker run -d -p 8000:8000 --name gan-api gan-mnist-api

# View logs
docker logs -f gan-api

# Stop container
docker stop gan-api
```

### Docker Configuration

The `docker-compose.yml` automatically mounts the trained model:

```yaml
services:
  gan-api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./generator_mnist.pth:/app/generator_mnist.pth:ro
    restart: unless-stopped
```

### Important Notes

- **Model file not included in repository** (too large for Git)
- Train locally first: `python train_gan.py`
- Docker uses CPU by default (sufficient for inference)
- For GPU support, use NVIDIA Docker with CUDA

---

## 🧪 Testing

### Comprehensive Test Suite

```bash
python test_api.py
```

**Tests Include:**
- ✅ Health check endpoint
- ✅ Model info retrieval
- ✅ Single digit generation
- ✅ Multiple digit generation (base64)
- ✅ Direct image generation
- ✅ Grid generation
- ✅ Random seed control

### Simple Usage Example

```bash
python use_api_simple.py
```

This will:
1. Check API health
2. Generate a single digit
3. Generate a 4×4 grid
4. Get model information
5. Test seeded generation

---

## 📊 Test Results

### Training Results

**Configuration:**
- Device: Mac M3 Pro (MPS GPU)
- Training Time: ~1-2 minutes
- Epochs: 10
- Final Losses:
  - Discriminator: 0.4658
  - Generator: 2.1837

**Generated Files:**
- Model weights: `generator_mnist.pth` (765,761 params)
- Sample images: `generated_samples/epoch_005.png`, `epoch_010.png`
- Loss plot: `training_losses.png`

### API Test Results

**Status**: ✅ **7/7 Tests Passed**

| Test | Status | Details |
|------|--------|---------|
| Health Check | ✓ PASSED | Model loaded, device: mps |
| Model Info | ✓ PASSED | 765,761 parameters |
| Single Digit | ✓ PASSED | Generated 28×28 image |
| Multiple Digits | ✓ PASSED | 8 images in base64 |
| Direct Image | ✓ PASSED | PNG image returned |
| Grid Generation | ✓ PASSED | 4×4 grid (112×112) |
| Random Seed | ✓ PASSED | Reproducible results |

### Quality Assessment

**Epoch 5**: Digits recognizable, basic shapes formed  
**Epoch 10**: Clear, well-defined digits with good variety

---

## 🎓 Training Details

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Batch Size | 128 |
| Noise Dimension | 100 |
| Learning Rate | 0.0002 |
| Optimizer | Adam (β₁=0.5, β₂=0.999) |
| Loss Function | Binary Cross Entropy with Logits |
| Epochs | 10 |

### Training Process

1. **Data Preparation**: MNIST normalized to [-1, 1]
2. **Weight Initialization**: Conv/BatchNorm with specific distributions
3. **Training Loop**:
   - Train Discriminator on real and fake images
   - Train Generator to fool Discriminator
   - Save samples every 5 epochs
4. **Output**: Model weights and generated samples

### Loss Functions

- **Discriminator**: `L_D = -[log(D(x)) + log(1 - D(G(z)))]`
- **Generator**: `L_G = -log(D(G(z)))`

### Device Support

The code automatically detects and uses:
1. **MPS** (Apple Silicon M1/M2/M3) ⚡️
2. **CUDA** (NVIDIA GPU)
3. **CPU** (fallback)

---

## 🔧 Troubleshooting

### Problem 1: Model Not Loaded

**Error**: `{"detail": "Model not loaded"}`

**Solution**:
```bash
# Train the model first
python train_gan.py

# Verify model file exists
ls -lh generator_mnist.pth

# Restart API
uv run uvicorn app.main:app --reload
```

### Problem 2: Port Already in Use

**Error**: `OSError: [Errno 48] Address already in use`

**Solution**:
```bash
# Use different port
uvicorn app.main:app --port 8001

# Or kill process using port 8000
lsof -ti:8000 | xargs kill -9
```

### Problem 3: Docker Daemon Not Running

**Error**: `Cannot connect to the Docker daemon`

**Solution**: Start Docker Desktop application

### Problem 4: Out of Memory

**Error**: `CUDA out of memory` or similar

**Solution**:
```python
# Edit train_gan.py, reduce batch size
BATCH_SIZE = 64  # or 32
```

### Problem 5: Slow Training

**Note**: CPU training is slower (~5-8 min)

**Solutions**:
- Use Mac with M-series chip (MPS) → 1-2 min
- Use NVIDIA GPU (CUDA) → 1-2 min
- Reduce epochs for testing

---

## 💡 Best Practices

### Development

1. **Use virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. **Enable auto-reload** during development:
   ```bash
   uvicorn app.main:app --reload
   ```

3. **Check lints** before committing:
   ```bash
   flake8 app/
   black app/
   ```

### Production

1. **Use multiple workers**:
   ```bash
   uvicorn app.main:app --workers 4
   ```

2. **Set environment variables**:
   ```bash
   export MODEL_PATH=/path/to/generator_mnist.pth
   export LOG_LEVEL=INFO
   ```

3. **Use process manager** (PM2, systemd, supervisor)

4. **Enable HTTPS** with reverse proxy (Nginx, Caddy)

---

## 🎯 Key Features

- ✅ **Exact Architecture**: Matches assignment specifications precisely
- ✅ **Multiple Generation Modes**: Single, batch, grid outputs
- ✅ **GPU Acceleration**: MPS, CUDA, and CPU support
- ✅ **Containerized**: Full Docker support with health checks
- ✅ **Well Documented**: Comprehensive documentation and examples
- ✅ **Fully Tested**: 7/7 tests passed
- ✅ **Production Ready**: Error handling, logging, health checks
- ✅ **Easy to Use**: Interactive Swagger UI, simple examples

---

## 📚 Technology Stack

| Component | Technology | Version |
|-----------|------------|---------|
| Language | Python | 3.12+ |
| Framework | FastAPI | 0.104.0+ |
| Server | Uvicorn | 0.24.0+ |
| ML Framework | PyTorch | 2.0.0+ |
| CV Library | TorchVision | 0.15.0+ |
| Image Processing | Pillow | 10.0.0+ |
| Package Manager | uv | Latest |
| Container | Docker | Latest |

---

## 📖 References

- [Generative Adversarial Networks (Goodfellow et al., 2014)](https://arxiv.org/abs/1406.2661)
- [MNIST Database](http://yann.lecun.com/exdb/mnist/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)

---

## 📄 License

This project is created for educational purposes as part of Columbia University SPS GenAI Course Assignment 3.

---

## ✅ Submission Checklist

### Files Included
- [x] Source code (`app/`)
- [x] Training script (`train_gan.py`)
- [x] Test suite (`test_api.py`)
- [x] Configuration files (`pyproject.toml`, `requirements.txt`)
- [x] Docker files (`Dockerfile`, `docker-compose.yml`)
- [x] Complete documentation (`README.md`)

### Files Excluded (Correctly)
- [x] Model weights (`*.pth`) - too large, can be retrained
- [x] Training outputs (`generated_samples/`, `*.png`)
- [x] Dataset (`data/`)
- [x] Python cache (`__pycache__/`, `*.pyc`)
- [x] Virtual environment (`.venv/`)

### Verification
- [x] Architecture matches specifications exactly
- [x] All tests pass (7/7)
- [x] Dockerfile builds successfully
- [x] Documentation is comprehensive
- [x] Code is clean and well-commented

---

## 🎉 Summary

**Project Status**: ✅ **Complete and Production-Ready**

This GAN implementation:
- Matches the assignment architecture exactly
- Trains successfully on MNIST in 1-2 minutes (M3 Pro)
- Generates high-quality handwritten digits
- Provides a complete REST API with 7 endpoints
- Includes comprehensive testing (7/7 passed)
- Supports Docker deployment
- Is fully documented and ready to use

**Next Steps**: Train the model, start the API, and generate digits!

```bash
# Quick start
python train_gan.py
uv run uvicorn app.main:app --reload
# Visit: http://localhost:8000/docs
```

---

**Author**: Michael Yin  
**Contact**: Columbia University SPS GenAI  
**Date**: November 2025
