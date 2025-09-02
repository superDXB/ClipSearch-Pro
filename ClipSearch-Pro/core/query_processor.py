# core/query_processor.py
"""
查询处理核心模块
负责解析、分析和优化查询请求
"""
import logging
from typing import Dict, Any

from config.system_config import cfg
from .query_enhancer import query_enhancer
from .query_models import QueryAnalysis, OptimizedParams  # 修改导入

logger = logging.getLogger(__name__)

class QueryProcessor:
    def __init__(self):
        from .query_analyzer import QueryAnalyzer  # 延迟导入，避免循环依赖
        from .query_optimizer import QueryOptimizer  # 延迟导入，避免循环依赖
        
        self.analyzer = QueryAnalyzer()
        self.optimizer = QueryOptimizer()
        
    def process_query(self, query_text: str = None, query_image: str = None) -> Dict[str, Any]:
        """
        处理查询请求，返回优化后的查询参数
        """
        # 分析查询
        analysis = self.analyzer.analyze(query_text, query_image)
        
        # 优化查询参数
        optimized_params = self.optimizer.optimize(analysis)
        
        return {
            'analysis': analysis,
            'params': optimized_params,
            'fusion_method': self._select_fusion_method(analysis)
        }
    
    def _select_fusion_method(self, analysis: QueryAnalysis) -> str:
        """根据查询分析选择融合方法"""
        if analysis.query_type == "text_only":
            return cfg.strategy_mapping["text_only"]
        elif analysis.query_type == "image_only":
            return cfg.strategy_mapping["image_only"]
        else:
            return cfg.strategy_mapping["mixed"]