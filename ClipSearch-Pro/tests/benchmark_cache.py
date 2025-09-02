# tests/benchmark_cache.py
#!/usr/bin/env python3
"""
缓存系统性能基准测试
"""
import time
import tempfile
import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

# 导入缓存系统
from core.unified_cache import unified_cache

def benchmark_cache_performance():
    """缓存性能基准测试"""
    # 创建测试环境
    test_dir = Path(tempfile.mkdtemp())
    image_paths = []
    
    # 创建多个测试图像
    for i in range(100):
        path = test_dir / f"test_image_{i}.jpg"
        img = Image.new('RGB', (100, 100), color=(i % 255, (i * 2) % 255, (i * 3) % 255))
        draw = ImageDraw.Draw(img)
        draw.text((10, 10), f"Image {i}", fill='white')
        img.save(path)
        image_paths.append(path)
    
    # 清空缓存
    unified_cache.clear()
    
    # 模拟编码操作的耗时
    def simulate_encoding():
        """模拟一个耗时的编码操作"""
        time.sleep(0.001)  # 模拟1毫秒的编码时间
        return np.random.rand(1024).astype(np.float32)
    
    # 测试无缓存性能
    print("测试无缓存性能...")
    start_time = time.time()
    
    for path in image_paths:
        # 模拟编码操作
        test_data = simulate_encoding()
    
    no_cache_total = time.time() - start_time
    print(f"无缓存总时间: {no_cache_total:.4f}秒")
    
    # 测试有缓存性能（第一次，全部未命中）
    print("测试有缓存性能（第一次，全部未命中）...")
    start_time = time.time()
    
    for path in image_paths:
        # 检查缓存
        cached = unified_cache.get("image", path)
        if cached is None:
            # 模拟编码操作
            test_data = simulate_encoding()
            unified_cache.set("image", path, test_data)
    
    first_run_total = time.time() - start_time
    print(f"第一次有缓存总时间: {first_run_total:.4f}秒")
    
    # 测试有缓存性能（第二次，全部命中）
    print("测试有缓存性能（第二次，全部命中）...")
    start_time = time.time()
    
    for path in image_paths:
        # 检查缓存
        cached = unified_cache.get("image", path)
    
    second_run_total = time.time() - start_time
    print(f"第二次有缓存总时间: {second_run_total:.4f}秒")
    
    # 计算性能提升
    if no_cache_total > 0:
        improvement = no_cache_total / second_run_total
        print(f"性能提升: {improvement:.2f}倍")
    else:
        print("无缓存时间为0，无法计算性能提升")
    
    # 检查缓存统计
    stats = unified_cache.stats()
    print(f"缓存统计: {stats}")
    
    # 清理
    shutil.rmtree(test_dir)
    
    return {
        "no_cache_total": no_cache_total,
        "first_run_total": first_run_total,
        "second_run_total": second_run_total,
        "improvement": improvement if no_cache_total > 0 else 0,
        "stats": stats
    }

if __name__ == '__main__':
    benchmark_cache_performance()