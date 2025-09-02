# tests/test_cache_system.py
#!/usr/bin/env python3
"""
缓存系统功能验证测试
"""
import unittest
import tempfile
import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

# 导入缓存系统
from core.unified_cache import unified_cache

class TestCacheSystem(unittest.TestCase):
    def setUp(self):
        """测试前设置"""
        self.test_dir = Path(tempfile.mkdtemp())
        self.image_path = self.test_dir / "test_image.jpg"
        
        # 创建一个测试图像
        img = Image.new('RGB', (100, 100), color='red')
        draw = ImageDraw.Draw(img)
        draw.text((10, 10), "Test Image", fill='white')
        img.save(self.image_path)
        
        # 清空缓存以确保测试环境干净
        unified_cache.clear()
    
    def tearDown(self):
        """测试后清理"""
        shutil.rmtree(self.test_dir)
    
    def test_basic_caching(self):
        """测试基本缓存功能"""
        # 第一次获取，应该未命中
        result1 = unified_cache.get("image", self.image_path)
        self.assertIsNone(result1, "第一次获取应该未命中缓存")
        
        # 设置缓存
        test_data = np.random.rand(1024).astype(np.float32)
        unified_cache.set("image", self.image_path, test_data)
        
        # 第二次获取，应该命中
        result2 = unified_cache.get("image", self.image_path)
        self.assertIsNotNone(result2, "第二次获取应该命中缓存")
        np.testing.assert_array_equal(result2, test_data, "缓存数据应该一致")
    
    def test_content_based_keys(self):
        """测试基于内容的缓存键"""
        # 创建两个相同内容的文件
        path1 = self.test_dir / "image1.jpg"
        path2 = self.test_dir / "image2.jpg"
        
        # 复制相同内容
        shutil.copy2(self.image_path, path1)
        shutil.copy2(self.image_path, path2)
        
        # 设置缓存
        test_data = np.random.rand(1024).astype(np.float32)
        unified_cache.set("image", path1, test_data)
        
        # 应该能从第二个路径获取相同缓存
        result = unified_cache.get("image", path2)
        self.assertIsNotNone(result, "相同内容应该命中缓存")
        np.testing.assert_array_equal(result, test_data, "缓存数据应该一致")
    
    def test_file_change_detection(self):
        """测试文件变化检测"""
        # 设置缓存
        test_data = np.random.rand(1024).astype(np.float32)
        unified_cache.set("image", self.image_path, test_data)
        
        # 第一次获取应该命中
        result1 = unified_cache.get("image", self.image_path)
        self.assertIsNotNone(result1, "应该命中缓存")
        
        # 修改文件内容
        img = Image.open(self.image_path)
        draw = ImageDraw.Draw(img)
        draw.text((50, 50), "Modified", fill='blue')
        img.save(self.image_path)
        
        # 再次获取应该未命中（因为文件已修改）
        result2 = unified_cache.get("image", self.image_path)
        self.assertIsNone(result2, "文件修改后应该未命中缓存")
    
    def test_cache_stats(self):
        """测试缓存统计"""
        # 初始统计
        initial_stats = unified_cache.stats()
        self.assertEqual(initial_stats['hits'], 0, "初始命中次数应为0")
        self.assertEqual(initial_stats['misses'], 0, "初始未命中次数应为0")
        
        # 进行一些操作
        unified_cache.get("image", self.image_path)  # 未命中
        test_data = np.random.rand(1024).astype(np.float32)
        unified_cache.set("image", self.image_path, test_data)
        unified_cache.get("image", self.image_path)  # 命中
        
        # 检查统计
        stats = unified_cache.stats()
        self.assertEqual(stats['hits'], 1, "应该有1次命中")
        self.assertEqual(stats['misses'], 1, "应该有1次未命中")
        self.assertAlmostEqual(stats['hit_rate'], 0.5, delta=0.01, msg="命中率应为50%")

if __name__ == '__main__':
    unittest.main()