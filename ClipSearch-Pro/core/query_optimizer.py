# core/query_optimizer.py
"""
查询优化器
根据查询分析结果优化搜索参数
"""
from typing import Dict, Any

from .query_models import QueryAnalysis, OptimizedParams  # 修改导入
from config.system_config import cfg

class QueryOptimizer:
    def __init__(self):
        self.default_params = {
            'text_weight': 0.5,
            'image_weight': 0.5,
            'top_k': cfg.topk_default,
            'rerank': False,
            'similarity_threshold': 0.3
        }
    
    def optimize(self, analysis: QueryAnalysis) -> Dict[str, Any]:
        """根据查询分析优化参数"""
        params = self.default_params.copy()
        
        # 根据查询类型调整权重
        if analysis.query_type == "text_only":
            params.update(self._optimize_text_only(analysis))
        elif analysis.query_type == "image_only":
            params.update(self._optimize_image_only(analysis))
        else:  # mixed
            params.update(self._optimize_mixed(analysis))
        
        return params

class QueryOptimizer:
    def __init__(self):
        self.default_params = {
            'text_weight': 0.5,
            'image_weight': 0.5,
            'top_k': cfg.topk_default,
            'rerank': False,
            'similarity_threshold': 0.3
        }
    
    def optimize(self, analysis: QueryAnalysis) -> Dict[str, Any]:
        """根据查询分析优化参数"""
        params = self.default_params.copy()
        
        # 根据查询类型调整权重
        if analysis.query_type == "text_only":
            params.update(self._optimize_text_only(analysis))
        elif analysis.query_type == "image_only":
            params.update(self._optimize_image_only(analysis))
        else:  # mixed
            params.update(self._optimize_mixed(analysis))
        
        return params
    
    def _optimize_text_only(self, analysis: QueryAnalysis) -> Dict[str, Any]:
        """优化纯文本查询参数"""
        return {
            'text_weight': 0.9,
            'image_weight': 0.1,
            'top_k': self._adjust_top_k(analysis.text_complexity),
            'rerank': analysis.text_complexity > 0.6,
            'similarity_threshold': 0.4
        }
    
    def _optimize_image_only(self, analysis: QueryAnalysis) -> Dict[str, Any]:
        """优化纯图像查询参数"""
        return {
            'text_weight': 0.1,
            'image_weight': 0.9,
            'top_k': 10,  # 图像查询通常需要更多结果
            'rerank': False,
            'similarity_threshold': 0.35
        }
    
    def _optimize_mixed(self, analysis: QueryAnalysis) -> Dict[str, Any]:
        """优化混合查询参数"""
        # 基于视觉重要性调整权重
        text_weight = 1.0 - analysis.visual_importance
        image_weight = analysis.visual_importance
        
        # 基于复杂度调整其他参数
        return {
            'text_weight': round(text_weight, 2),
            'image_weight': round(image_weight, 2),
            'top_k': self._adjust_top_k(analysis.text_complexity),
            'rerank': analysis.text_complexity > 0.5,
            'similarity_threshold': 0.3
        }
    
    def _adjust_top_k(self, complexity: float) -> int:
        """根据查询复杂度调整返回结果数量"""
        if complexity < 0.3:
            return 5  # 简单查询返回较少结果
        elif complexity < 0.7:
            return cfg.topk_default  # 中等复杂度使用默认值
        else:
            return cfg.topk_default + 5  # 复杂查询返回更多结果