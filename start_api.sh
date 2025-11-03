#!/bin/bash

# Start API Script
# This script starts the FastAPI server for the GAN MNIST Digit Generator

echo "=========================================="
echo "GAN MNIST Digit Generator API"
echo "=========================================="

# Check if generator model exists
if [ ! -f "generator_mnist.pth" ]; then
    echo "⚠️  Warning: generator_mnist.pth not found!"
    echo "Please train the model first by running:"
    echo "  python train_gan.py"
    echo ""
    read -p "Do you want to continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "📦 Virtual environment not found. Installing dependencies..."
    if command -v uv &> /dev/null; then
        uv sync
    else
        echo "⚠️  uv not found. Install it with: pip install uv"
        echo "Or use pip: pip install -r requirements.txt"
        exit 1
    fi
fi

echo ""
echo "🚀 Starting FastAPI server..."
echo "API will be available at: http://localhost:8000"
echo "Swagger UI: http://localhost:8000/docs"
echo ""

# Start the server
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

