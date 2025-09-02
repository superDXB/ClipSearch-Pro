# tests/test_integration.py
#!/usr/bin/env python3
"""
缓存系统集成测试
"""
import unittest
import tempfile
import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

# 导入主系统组件
from core.clip_chinese import encode_image_safe, load_chinese_clip
from core.unified_cache import unified_cache

class TestIntegration(unittest.TestCase):
    def setUp(self):
        """测试前设置"""
        self.test_dir = Path(tempfile.mkdtemp())
        self.image_path = self.test_dir / "test_image.jpg"
        
        # 创建一个测试图像
        img = Image.new('RGB', (224, 224), color='red')  # CLIP模型需要的尺寸
        draw = ImageDraw.Draw(img)
        draw.text((10, 10), "Test Image", fill='white')
        img.save(self.image_path)
        
        # 加载模型
        self.model, self.preprocess, _ = load_chinese_clip()
        
        # 清空缓存
        unified_cache.clear()
    
    def tearDown(self):
        """测试后清理"""
        shutil.rmtree(self.test_dir)
    
    def test_encode_with_caching(self):
        """测试编码函数与缓存的集成"""
        # 第一次编码，应该未命中缓存
        result1 = encode_image_safe(self.model, self.preprocess, self.image_path)
        self.assertIsNotNone(result1, "第一次编码应该成功")
        
        # 检查缓存统计
        stats = unified_cache.stats()
        self.assertEqual(stats['misses'], 1, "应该有一次未命中")
        
        # 第二次编码，应该命中缓存
        result2 = encode_image_safe(self.model, self.preprocess, self.image_path)
        self.assertIsNotNone(result2, "第二次编码应该成功")
        
        # 检查缓存统计
        stats = unified_cache.stats()
        self.assertEqual(stats['hits'], 1, "应该有一次命中")
        
        # 检查结果一致性
        np.testing.assert_array_equal(result1, result2, "两次编码结果应该一致")
    
    def test_file_change_with_encoding(self):
        """测试文件变化对编码缓存的影响"""
        # 第一次编码
        result1 = encode_image_safe(self.model, self.preprocess, self.image_path)
        self.assertIsNotNone(result1, "第一次编码应该成功")
        
        # 修改图像
        img = Image.open(self.image_path)
        draw = ImageDraw.Draw(img)
        draw.rectangle([50, 50, 150, 150], fill='blue')
        img.save(self.image_path)
        
        # 第二次编码，应该重新编码（因为文件已修改）
        result2 = encode_image_safe(self.model, self.preprocess, self.image_path)
        self.assertIsNotNone(result2, "第二次编码应该成功")
        
        # 检查缓存统计
        stats = unified_cache.stats()
        self.assertEqual(stats['misses'], 2, "应该有两次未命中（第一次和修改后）")
        self.assertEqual(stats['hits'], 0, "应该没有命中")

if __name__ == '__main__':
    unittest.main()