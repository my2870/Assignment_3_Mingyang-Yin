"""
GAN Model Implementation for MNIST Digit Generation
Architecture exactly as specified in Assignment 3
"""

import torch
import torch.nn as nn


class Generator(nn.Module):
    """
    Generator Network
    
    Architecture:
    - Input: Noise vector of shape (BATCH_SIZE, 100)
    - Fully connected layer to 7×7×128, then reshape
    - ConvTranspose2D: 128 → 64, kernel size 4, stride 2, padding 1 ⇒ output size 14×14
      - Followed by BatchNorm2D and ReLU
    - ConvTranspose2D: 64 → 1, kernel size 4, stride 2, padding 1 ⇒ output size 28×28
      - Followed by Tanh activation
    """
    
    def __init__(self, noise_dim=100):
        super(Generator, self).__init__()
        
        self.noise_dim = noise_dim
        
        # Fully connected layer: 100 → 7×7×128 = 6272
        self.fc = nn.Linear(noise_dim, 7 * 7 * 128)
        
        # ConvTranspose2D: 128 → 64, kernel 4, stride 2, padding 1
        # Input: (128, 7, 7) → Output: (64, 14, 14)
        self.conv1 = nn.ConvTranspose2d(
            in_channels=128,
            out_channels=64,
            kernel_size=4,
            stride=2,
            padding=1
        )
        self.bn1 = nn.BatchNorm2d(64)
        
        # ConvTranspose2D: 64 → 1, kernel 4, stride 2, padding 1
        # Input: (64, 14, 14) → Output: (1, 28, 28)
        self.conv2 = nn.ConvTranspose2d(
            in_channels=64,
            out_channels=1,
            kernel_size=4,
            stride=2,
            padding=1
        )
    
    def forward(self, z):
        """
        Forward pass through Generator
        
        Args:
            z: Noise vector of shape (batch_size, 100)
            
        Returns:
            Generated images of shape (batch_size, 1, 28, 28)
        """
        # Fully connected layer
        x = self.fc(z)
        
        # Reshape to (batch_size, 128, 7, 7)
        x = x.view(-1, 128, 7, 7)
        
        # ConvTranspose layer 1 + BatchNorm + ReLU
        x = self.conv1(x)
        x = self.bn1(x)
        x = nn.ReLU()(x)
        
        # ConvTranspose layer 2 + Tanh
        x = self.conv2(x)
        x = nn.Tanh()(x)
        
        return x


class Discriminator(nn.Module):
    """
    Discriminator Network
    
    Architecture:
    - Input: Image of shape (1, 28, 28)
    - Conv2D: 1 → 64, kernel size 4, stride 2, padding 1 ⇒ output size 14×14
      - Followed by LeakyReLU(0.2)
    - Conv2D: 64 → 128, kernel size 4, stride 2, padding 1 ⇒ output size 7×7
      - Followed by BatchNorm2D and LeakyReLU(0.2)
    - Flatten and apply Linear layer to get a single output (real/fake probability)
    """
    
    def __init__(self):
        super(Discriminator, self).__init__()
        
        # Conv2D: 1 → 64, kernel 4, stride 2, padding 1
        # Input: (1, 28, 28) → Output: (64, 14, 14)
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=4,
            stride=2,
            padding=1
        )
        
        # Conv2D: 64 → 128, kernel 4, stride 2, padding 1
        # Input: (64, 14, 14) → Output: (128, 7, 7)
        self.conv2 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=4,
            stride=2,
            padding=1
        )
        self.bn2 = nn.BatchNorm2d(128)
        
        # Fully connected layer: 128×7×7 = 6272 → 1
        self.fc = nn.Linear(128 * 7 * 7, 1)
    
    def forward(self, x):
        """
        Forward pass through Discriminator
        
        Args:
            x: Input images of shape (batch_size, 1, 28, 28)
            
        Returns:
            Output logits of shape (batch_size, 1)
        """
        # Conv layer 1 + LeakyReLU
        x = self.conv1(x)
        x = nn.LeakyReLU(0.2)(x)
        
        # Conv layer 2 + BatchNorm + LeakyReLU
        x = self.conv2(x)
        x = self.bn2(x)
        x = nn.LeakyReLU(0.2)(x)
        
        # Flatten
        x = x.view(-1, 128 * 7 * 7)
        
        # Fully connected layer (output logits, not probabilities)
        x = self.fc(x)
        
        return x


def get_gan_models(noise_dim=100, pretrained_generator_path=None, pretrained_discriminator_path=None):
    """
    Factory function to create GAN models
    
    Args:
        noise_dim: Dimension of input noise vector (default: 100)
        pretrained_generator_path: Path to pretrained generator weights
        pretrained_discriminator_path: Path to pretrained discriminator weights
        
    Returns:
        Tuple of (generator, discriminator)
    """
    generator = Generator(noise_dim=noise_dim)
    discriminator = Discriminator()
    
    # Load pretrained weights if provided
    if pretrained_generator_path:
        generator.load_state_dict(
            torch.load(pretrained_generator_path, map_location=torch.device('cpu'))
        )
        generator.eval()
    
    if pretrained_discriminator_path:
        discriminator.load_state_dict(
            torch.load(pretrained_discriminator_path, map_location=torch.device('cpu'))
        )
        discriminator.eval()
    
    return generator, discriminator


if __name__ == "__main__":
    # Test the models
    print("="*60)
    print("Testing GAN Architecture")
    print("="*60)
    
    # Create models
    generator = Generator(noise_dim=100)
    discriminator = Discriminator()
    
    print("\nGenerator Architecture:")
    print(generator)
    print("\n" + "="*60)
    
    print("\nDiscriminator Architecture:")
    print(discriminator)
    print("\n" + "="*60)
    
    # Test Generator
    print("\nTesting Generator:")
    noise = torch.randn(4, 100)  # Batch of 4
    fake_images = generator(noise)
    print(f"Input noise shape: {noise.shape}")
    print(f"Generated images shape: {fake_images.shape}")
    print(f"Expected shape: torch.Size([4, 1, 28, 28])")
    print(f"Match: {fake_images.shape == torch.Size([4, 1, 28, 28])}")
    
    # Test Discriminator
    print("\nTesting Discriminator:")
    real_images = torch.randn(4, 1, 28, 28)
    output = discriminator(real_images)
    print(f"Input images shape: {real_images.shape}")
    print(f"Discriminator output shape: {output.shape}")
    print(f"Expected shape: torch.Size([4, 1])")
    print(f"Match: {output.shape == torch.Size([4, 1])}")
    
    print("\n" + "="*60)
    print("Architecture test completed successfully!")
    print("="*60)

