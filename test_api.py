"""
Test script for GAN MNIST Digit Generator API
Tests all endpoints and provides example usage
"""

import requests
import json
import base64
from PIL import Image
import io


BASE_URL = "http://localhost:8000"


def test_health_check():
    """Test health check endpoint"""
    print("\n" + "="*60)
    print("Testing Health Check Endpoint")
    print("="*60)
    
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_model_info():
    """Test model info endpoint"""
    print("\n" + "="*60)
    print("Testing Model Info Endpoint")
    print("="*60)
    
    try:
        response = requests.get(f"{BASE_URL}/model_info")
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"Model Type: {data['model_type']}")
            print(f"Architecture: {data['architecture']}")
            print(f"Input Shape: {data['input_shape']}")
            print(f"Output Shape: {data['output_shape']}")
            print(f"Noise Dimension: {data['noise_dimension']}")
            print(f"Trainable Parameters: {data['trainable_parameters']:,}")
        else:
            print(f"Error Response: {response.text}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_generate_single():
    """Test single digit generation"""
    print("\n" + "="*60)
    print("Testing Single Digit Generation")
    print("="*60)
    
    try:
        response = requests.post(f"{BASE_URL}/generate?num_images=1")
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"Number of Images: {data['num_images']}")
            print(f"Message: {data['message']}")
            
            # Decode and save first image
            img_data = base64.b64decode(data['images_base64'][0])
            img = Image.open(io.BytesIO(img_data))
            img.save("test_generated_single.png")
            print("Saved generated image to: test_generated_single.png")
            print(f"Image size: {img.size}")
        else:
            print(f"Error Response: {response.text}")
        
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_generate_multiple():
    """Test multiple digit generation"""
    print("\n" + "="*60)
    print("Testing Multiple Digit Generation")
    print("="*60)
    
    try:
        num_images = 8
        response = requests.post(f"{BASE_URL}/generate?num_images={num_images}")
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"Number of Images: {data['num_images']}")
            print(f"Message: {data['message']}")
            
            # Decode and save images
            for i, img_base64 in enumerate(data['images_base64']):
                img_data = base64.b64decode(img_base64)
                img = Image.open(io.BytesIO(img_data))
                img.save(f"test_generated_{i+1}.png")
            
            print(f"Saved {num_images} generated images")
        else:
            print(f"Error Response: {response.text}")
        
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_generate_image_direct():
    """Test direct image generation endpoint"""
    print("\n" + "="*60)
    print("Testing Direct Image Generation")
    print("="*60)
    
    try:
        response = requests.get(f"{BASE_URL}/generate_image")
        print(f"Status Code: {response.status_code}")
        print(f"Content Type: {response.headers.get('content-type')}")
        
        if response.status_code == 200:
            # Save image
            img = Image.open(io.BytesIO(response.content))
            img.save("test_generated_direct.png")
            print("Saved generated image to: test_generated_direct.png")
            print(f"Image size: {img.size}")
        else:
            print(f"Error Response: {response.text}")
        
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_generate_grid():
    """Test grid generation endpoint"""
    print("\n" + "="*60)
    print("Testing Grid Generation")
    print("="*60)
    
    try:
        rows, cols = 4, 4
        response = requests.post(f"{BASE_URL}/generate_grid?rows={rows}&cols={cols}")
        print(f"Status Code: {response.status_code}")
        print(f"Content Type: {response.headers.get('content-type')}")
        
        if response.status_code == 200:
            # Save grid image
            img = Image.open(io.BytesIO(response.content))
            img.save("test_generated_grid.png")
            print(f"Saved {rows}x{cols} grid to: test_generated_grid.png")
            print(f"Grid size: {img.size}")
        else:
            print(f"Error Response: {response.text}")
        
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_random_seed():
    """Test random seed setting"""
    print("\n" + "="*60)
    print("Testing Random Seed Setting")
    print("="*60)
    
    try:
        seed = 42
        response = requests.get(f"{BASE_URL}/random_seed?seed={seed}")
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"Status: {data['status']}")
            print(f"Message: {data['message']}")
            print(f"Seed: {data['seed']}")
            
            # Generate two images with the same seed
            response1 = requests.get(f"{BASE_URL}/generate_image")
            img1 = Image.open(io.BytesIO(response1.content))
            
            # Reset seed
            requests.get(f"{BASE_URL}/random_seed?seed={seed}")
            response2 = requests.get(f"{BASE_URL}/generate_image")
            img2 = Image.open(io.BytesIO(response2.content))
            
            # Save for comparison
            img1.save("test_seed_1.png")
            img2.save("test_seed_2.png")
            print("Saved seeded images for comparison")
        else:
            print(f"Error Response: {response.text}")
        
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def run_all_tests():
    """Run all API tests"""
    print("\n" + "="*60)
    print("GAN MNIST Digit Generator API - Test Suite")
    print("="*60)
    print(f"Testing API at: {BASE_URL}")
    
    results = {
        "Health Check": test_health_check(),
        "Model Info": test_model_info(),
        "Generate Single Digit": test_generate_single(),
        "Generate Multiple Digits": test_generate_multiple(),
        "Direct Image Generation": test_generate_image_direct(),
        "Grid Generation": test_generate_grid(),
        "Random Seed": test_random_seed()
    }
    
    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    
    for test_name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name:30s}: {status}")
    
    total = len(results)
    passed = sum(results.values())
    print(f"\nTotal: {passed}/{total} tests passed")
    
    return all(results.values())


def demo_usage():
    """Demonstrate API usage with examples"""
    print("\n" + "="*60)
    print("API Usage Examples")
    print("="*60)
    
    print("\n1. Generate a single digit:")
    print("   curl -X POST 'http://localhost:8000/generate?num_images=1'")
    
    print("\n2. Generate multiple digits:")
    print("   curl -X POST 'http://localhost:8000/generate?num_images=16'")
    
    print("\n3. Get a direct image:")
    print("   curl 'http://localhost:8000/generate_image' --output digit.png")
    
    print("\n4. Generate a grid:")
    print("   curl -X POST 'http://localhost:8000/generate_grid?rows=5&cols=5' --output grid.png")
    
    print("\n5. Set random seed:")
    print("   curl 'http://localhost:8000/random_seed?seed=42'")
    
    print("\n6. Get model info:")
    print("   curl 'http://localhost:8000/model_info'")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        demo_usage()
    else:
        # Run all tests
        success = run_all_tests()
        
        # Show usage examples
        demo_usage()
        
        sys.exit(0 if success else 1)

