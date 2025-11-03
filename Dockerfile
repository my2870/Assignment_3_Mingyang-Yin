# Assignment 3 - GAN MNIST Digit Generator API
# Use Python 3.12 slim image
FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv for dependency management
RUN pip install uv

# Copy dependency files
COPY pyproject.toml ./

# Copy application code
COPY app/ ./app/

# Install Python dependencies using uv sync
RUN uv sync --frozen || uv sync

# Copy trained model weights (if available)
# Note: Model file not included in repo. Train locally first with: python train_gan.py
# Uncomment the line below if you have trained the model:
# COPY generator_mnist.pth ./

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application using uv
CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

