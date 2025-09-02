# tests/test_index_optimization.py
"""
索引优化功能测试
"""
import unittest
from pathlib import Path
import numpy as np

from core.index_analyzer import IndexAnalyzer
from core.index_optimizer import IndexOptimizer

class TestIndexOptimization(unittest.TestCase):
    def setUp(self):
        self.index_path = Path("cache/faiss_ivf.index")
        self.analyzer = IndexAnalyzer(self.index_path)
        self.optimizer = IndexOptimizer(self.index_path, Path("cache/clip.db"))
    
    def test_index_analysis(self):
        """测试索引分析功能"""
        stats = self.analyzer.analyze_index()
        self.assertIn("basic_info", stats)
        self.assertIn("performance_metrics", stats)
        self.assertIn("memory_usage", stats)
    
    def test_incremental_update(self):
        """测试增量更新功能"""
        # 生成测试向量
        test_vectors = [np.random.rand(1024).astype('float32') for _ in range(10)]
        test_ids = list(range(1000, 1010))
        
        success = self.optimizer.incremental_update(test_vectors, test_ids)
        self.assertTrue(success)
    
    def test_recommendations(self):
        """测试优化建议生成"""
        stats = self.analyzer.analyze_index()
        recommendations = self.analyzer.generate_recommendations()
        self.assertIn("recommendations", recommendations)