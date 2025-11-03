#!/usr/bin/env python3
"""
简单的API使用示例 - 生成手写数字
直接运行这个文件即可！
"""

import requests
from PIL import Image
import io

BASE_URL = "http://localhost:8000"

print("=" * 60)
print("GAN MNIST 数字生成器 - 简单示例")
print("=" * 60)

# 1. 检查API状态
print("\n1. 检查API状态...")
try:
    response = requests.get(f"{BASE_URL}/health")
    health = response.json()
    print(f"   ✓ API状态: {health['status']}")
    print(f"   ✓ 设备: {health['device']}")
    print(f"   ✓ 模型已加载: {health['model_loaded']}")
except Exception as e:
    print(f"   ✗ 错误: {e}")
    print(f"   请确保API正在运行: uvicorn app.main:app --reload")
    exit(1)

# 2. 生成单个数字
print("\n2. 生成单个数字...")
try:
    response = requests.get(f"{BASE_URL}/generate_image")
    img = Image.open(io.BytesIO(response.content))
    img.save("generated_digit.png")
    print(f"   ✓ 已保存: generated_digit.png")
    img.show()  # 打开图片查看
except Exception as e:
    print(f"   ✗ 错误: {e}")

# 3. 生成4×4网格
print("\n3. 生成4×4数字网格...")
try:
    response = requests.post(f"{BASE_URL}/generate_grid?rows=4&cols=4")
    img = Image.open(io.BytesIO(response.content))
    img.save("generated_grid_4x4.png")
    print(f"   ✓ 已保存: generated_grid_4x4.png")
    img.show()  # 打开图片查看
except Exception as e:
    print(f"   ✗ 错误: {e}")

# 4. 获取模型信息
print("\n4. 获取模型信息...")
try:
    response = requests.get(f"{BASE_URL}/model_info")
    info = response.json()
    print(f"   模型类型: {info['model_type']}")
    print(f"   架构: {info['architecture']}")
    print(f"   输入形状: {info['input_shape']}")
    print(f"   输出形状: {info['output_shape']}")
    print(f"   参数数量: {info['trainable_parameters']:,}")
except Exception as e:
    print(f"   ✗ 错误: {e}")

# 5. 使用固定种子生成（可重现）
print("\n5. 使用固定种子生成...")
try:
    # 设置种子
    requests.get(f"{BASE_URL}/random_seed?seed=42")
    
    # 生成第一张
    response = requests.get(f"{BASE_URL}/generate_image")
    img1 = Image.open(io.BytesIO(response.content))
    img1.save("seeded_digit_1.png")
    
    # 重置相同种子
    requests.get(f"{BASE_URL}/random_seed?seed=42")
    
    # 生成第二张（应该相同）
    response = requests.get(f"{BASE_URL}/generate_image")
    img2 = Image.open(io.BytesIO(response.content))
    img2.save("seeded_digit_2.png")
    
    print(f"   ✓ 已保存: seeded_digit_1.png")
    print(f"   ✓ 已保存: seeded_digit_2.png")
    print(f"   ℹ️  两张图片应该完全相同（因为使用了相同的种子）")
except Exception as e:
    print(f"   ✗ 错误: {e}")

print("\n" + "=" * 60)
print("✓ 完成！请查看生成的图片文件")
print("=" * 60)
print("\n生成的文件:")
print("  - generated_digit.png")
print("  - generated_grid_4x4.png")
print("  - seeded_digit_1.png")
print("  - seeded_digit_2.png")
print("\n更多用法请查看: API_USAGE_GUIDE.md")
print("或访问: http://localhost:8000/docs")

