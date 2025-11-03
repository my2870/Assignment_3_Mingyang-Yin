"""
Training Script for GAN on MNIST Dataset
Trains the GAN model and saves the trained weights
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import os
from app.gan_model import Generator, Discriminator


# Hyperparameters
BATCH_SIZE = 128
NOISE_DIM = 100
NUM_EPOCHS = 10  # Reduced for faster testing (assignment example uses 4)
LEARNING_RATE = 0.0002
BETA1 = 0.5  # Beta1 for Adam optimizer
# Device selection: MPS for Apple Silicon, CUDA for NVIDIA, CPU as fallback
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# Paths for saving models
GENERATOR_PATH = "generator_mnist.pth"
DISCRIMINATOR_PATH = "discriminator_mnist.pth"
SAMPLES_DIR = "generated_samples"


def save_generated_images(generator, epoch, noise_dim=100, num_images=16):
    """
    Generate and save sample images during training
    
    Args:
        generator: Generator model
        epoch: Current epoch number
        noise_dim: Dimension of noise vector
        num_images: Number of images to generate
    """
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    
    generator.eval()
    with torch.no_grad():
        # Generate random noise
        noise = torch.randn(num_images, noise_dim).to(DEVICE)
        fake_images = generator(noise)
        
        # Denormalize from [-1, 1] to [0, 1]
        fake_images = (fake_images + 1) / 2
        
        # Convert to numpy and create grid
        fake_images = fake_images.cpu().numpy()
        
        # Create a grid
        fig, axes = plt.subplots(4, 4, figsize=(8, 8))
        for i, ax in enumerate(axes.flat):
            ax.imshow(fake_images[i, 0], cmap='gray')
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(f"{SAMPLES_DIR}/epoch_{epoch:03d}.png")
        plt.close()
    
    generator.train()


def train_gan():
    """
    Main training function for GAN
    """
    print("="*60)
    print("GAN Training on MNIST Dataset")
    print("="*60)
    print(f"Device: {DEVICE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Noise Dimension: {NOISE_DIM}")
    print(f"Number of Epochs: {NUM_EPOCHS}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print("="*60)
    
    # Prepare MNIST dataset
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))  # Normalize to [-1, 1]
    ])
    
    train_dataset = datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        drop_last=True  # Drop last incomplete batch
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Batches per epoch: {len(train_loader)}")
    print("="*60)
    
    # Initialize models
    generator = Generator(noise_dim=NOISE_DIM).to(DEVICE)
    discriminator = Discriminator().to(DEVICE)
    
    # Initialize weights
    def weights_init(m):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif classname.find('BatchNorm') != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)
    
    generator.apply(weights_init)
    discriminator.apply(weights_init)
    
    # Loss function - Binary Cross Entropy with Logits (more stable)
    criterion = nn.BCEWithLogitsLoss()
    
    # Optimizers
    optimizer_G = optim.Adam(generator.parameters(), lr=LEARNING_RATE, betas=(BETA1, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=LEARNING_RATE, betas=(BETA1, 0.999))
    
    # Training loop
    G_losses = []
    D_losses = []
    
    print("\nStarting Training...")
    print("="*60)
    
    for epoch in range(NUM_EPOCHS):
        epoch_G_loss = 0
        epoch_D_loss = 0
        
        for i, (real_images, _) in enumerate(train_loader):
            batch_size = real_images.size(0)
            real_images = real_images.to(DEVICE)
            
            # Labels for real and fake images
            real_labels = torch.ones(batch_size, 1).to(DEVICE)
            fake_labels = torch.zeros(batch_size, 1).to(DEVICE)
            
            # ============================================
            # Train Discriminator
            # ============================================
            optimizer_D.zero_grad()
            
            # Real images
            real_outputs = discriminator(real_images)
            d_loss_real = criterion(real_outputs, real_labels)
            
            # Fake images
            noise = torch.randn(batch_size, NOISE_DIM).to(DEVICE)
            fake_images = generator(noise)
            fake_outputs = discriminator(fake_images.detach())
            d_loss_fake = criterion(fake_outputs, fake_labels)
            
            # Total discriminator loss
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optimizer_D.step()
            
            # ============================================
            # Train Generator
            # ============================================
            optimizer_G.zero_grad()
            
            # Generate fake images and try to fool discriminator
            noise = torch.randn(batch_size, NOISE_DIM).to(DEVICE)
            fake_images = generator(noise)
            fake_outputs = discriminator(fake_images)
            
            # Generator wants discriminator to think fake images are real
            g_loss = criterion(fake_outputs, real_labels)
            g_loss.backward()
            optimizer_G.step()
            
            # Accumulate losses
            epoch_G_loss += g_loss.item()
            epoch_D_loss += d_loss.item()
            
            # Print progress
            if (i + 1) % 100 == 0:
                print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] "
                      f"Batch [{i+1}/{len(train_loader)}] "
                      f"D_loss: {d_loss.item():.4f} "
                      f"G_loss: {g_loss.item():.4f}")
        
        # Calculate average losses for the epoch
        avg_G_loss = epoch_G_loss / len(train_loader)
        avg_D_loss = epoch_D_loss / len(train_loader)
        
        G_losses.append(avg_G_loss)
        D_losses.append(avg_D_loss)
        
        print(f"\nEpoch [{epoch+1}/{NUM_EPOCHS}] "
              f"Avg D_loss: {avg_D_loss:.4f} "
              f"Avg G_loss: {avg_G_loss:.4f}")
        
        # Save generated samples every 5 epochs
        if (epoch + 1) % 5 == 0:
            save_generated_images(generator, epoch + 1, NOISE_DIM)
            print(f"Saved generated samples for epoch {epoch+1}")
        
        print("="*60)
    
    # Save final models
    torch.save(generator.state_dict(), GENERATOR_PATH)
    torch.save(discriminator.state_dict(), DISCRIMINATOR_PATH)
    
    print("\n" + "="*60)
    print("Training Completed!")
    print(f"Generator saved to: {GENERATOR_PATH}")
    print(f"Discriminator saved to: {DISCRIMINATOR_PATH}")
    print(f"Generated samples saved to: {SAMPLES_DIR}/")
    print("="*60)
    
    # Plot training losses
    plt.figure(figsize=(10, 5))
    plt.plot(G_losses, label='Generator Loss')
    plt.plot(D_losses, label='Discriminator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('GAN Training Losses')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_losses.png')
    print("Training loss plot saved to: training_losses.png")
    
    # Generate final samples
    print("\nGenerating final samples...")
    save_generated_images(generator, NUM_EPOCHS, NOISE_DIM, num_images=64)
    
    return generator, discriminator, G_losses, D_losses


if __name__ == "__main__":
    train_gan()

