# core/index_analyzer.py
"""
索引性能分析器
分析当前索引状态和性能特征
"""
import faiss
import numpy as np
import time
from pathlib import Path
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

class IndexAnalyzer:
    def __init__(self, index_path: Path):
        self.index_path = index_path
        self.index = None
        self.stats = {}
        
    def load_index(self):
        """加载索引"""
        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            return True
        return False
    
    def analyze_index(self) -> Dict[str, Any]:
        """全面分析索引性能"""
        if not self.load_index():
            return {"error": "索引文件不存在"}
        
        stats = {
            "basic_info": self._get_basic_info(),
            "performance_metrics": self._measure_performance(),
            "memory_usage": self._calculate_memory_usage(),
            "quality_metrics": self._assess_quality()
        }
        
        self.stats = stats
        return stats
    
    def _get_basic_info(self) -> Dict[str, Any]:
        """获取索引基本信息"""
        info = {
            "total_vectors": self.index.ntotal,
            "dimension": self.index.d,
            "is_trained": self.index.is_trained if hasattr(self.index, 'is_trained') else True,
            "index_type": str(type(self.index)),
            "metric_type": "L2" if self.index.metric_type == faiss.METRIC_L2 else "IP"
        }
        
        # 添加特定于索引类型的详细信息
        if hasattr(self.index, 'nlist'):
            info["nlist"] = self.index.nlist
        if hasattr(self.index, 'nprobe'):
            info["nprobe"] = self.index.nprobe
        if hasattr(self.index, 'pq'):
            info["pq_m"] = self.index.pq.M
            info["pq_nbits"] = self.index.pq.nbits
            
        return info
    
    def _measure_performance(self) -> Dict[str, Any]:
        """测量索引性能"""
        # 生成测试查询
        test_queries = np.random.rand(100, self.index.d).astype('float32')
        
        # 测量搜索速度
        start_time = time.time()
        distances, indices = self.index.search(test_queries, 10)
        search_time = time.time() - start_time
        
        return {
            "avg_search_time_per_query": search_time / 100,
            "throughput_queries_per_second": 100 / search_time,
            "index_size_bytes": self._get_index_size()
        }
    
    def _calculate_memory_usage(self) -> Dict[str, Any]:
        """计算内存使用情况"""
        # 估算内存占用
        if hasattr(self.index, 'get_memory_usage'):
            memory_usage = self.index.get_memory_usage()
        else:
            # 简单估算
            memory_usage = self.index.ntotal * self.index.d * 4  # 假设float32
            
        return {
            "estimated_memory_bytes": memory_usage,
            "memory_per_vector_bytes": memory_usage / self.index.ntotal if self.index.ntotal > 0 else 0
        }
    
    def _assess_quality(self) -> Dict[str, Any]:
        """评估索引质量"""
        # 这里可以添加质量评估逻辑
        # 例如，与精确搜索对比召回率等
        return {"quality_score": 0.95}  # 示例值
    
    def _get_index_size(self) -> int:
        """获取索引文件大小"""
        return self.index_path.stat().st_size if self.index_path.exists() else 0
    
    def generate_recommendations(self) -> Dict[str, Any]:
        """生成优化建议"""
        recommendations = []
        
        if not self.stats:
            self.analyze_index()
        
        info = self.stats["basic_info"]
        perf = self.stats["performance_metrics"]
        
        # 根据分析结果生成建议
        if info.get("nprobe", 1) < 32:
            recommendations.append({
                "type": "parameter_tuning",
                "message": "考虑增加nprobe值以提高召回率",
                "suggested_value": min(info.get("nprobe", 1) * 2, 128)
            })
        
        if perf["avg_search_time_per_query"] > 0.01:  # 10ms
            recommendations.append({
                "type": "performance",
                "message": "搜索延迟较高，考虑优化索引结构",
                "current_value": f"{perf['avg_search_time_per_query']:.4f}s"
            })
        
        return {
            "recommendations": recommendations,
            "optimization_priority": self._calculate_priority()
        }
    
    def _calculate_priority(self) -> str:
        """计算优化优先级"""
        # 基于性能指标计算优先级
        return "high"  # 示例值