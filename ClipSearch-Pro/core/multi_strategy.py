# core/multi_strategy.py
import numpy as np
import logging
from config.system_config import cfg
from .fusion_optimized import OptimizedVectorFusion  # 使用相对导入

logger = logging.getLogger(__name__)

class MultiStrategyFusionSystem:
    def __init__(self):
        self.fusion = OptimizedVectorFusion()
        
        # 为不同查询类型定义最佳策略
        self.strategy_map = cfg.strategy_mapping
    
    def fuse_vectors(self, txt_vec, img_vec, query_text=None, query_image=None):
        """根据查询类型选择最佳融合策略"""
        # 确定查询类型
        if query_text and not query_image:
            query_type = "text_only"
        elif query_image and not query_text:
            query_type = "image_only"
        else:
            query_type = "mixed"
        
        # 选择策略
        strategy = self.strategy_map[query_type]
        
        # 应用策略
        if strategy == "dynamic_improved":
            # 使用改进的动态权重策略
            return self.fusion.dynamic_weighting_improved(txt_vec, img_vec, query_text, query_image)
        elif strategy == "specialized":
            # 使用专用融合策略
            return self.fusion.specialized_fusion(txt_vec, img_vec, query_text, query_image)
        else:
            # 使用标准融合方法
            return self.fusion.fuse_with_cache(txt_vec, img_vec, 0.5, 0.5, strategy)
    
    def update_strategy(self, query_type, strategy):
        """更新某个查询类型的策略"""
        self.strategy_map[query_type] = strategy

# 全局多策略系统实例
multi_strategy_system = MultiStrategyFusionSystem()

def fuse_with_multi_strategy(txt_vec, img_vec, w_text=1.0, w_img=1.0, method="auto", query_text=None, query_image=None):
    """
    多策略向量融合函数
    """
    # 如果指定了方法，使用指定方法
    if method != "auto":
        return multi_strategy_system.fusion.fuse_with_cache(
            txt_vec, img_vec, w_text, w_img, method, query_text, query_image
        )
    
    # 否则使用自动策略选择
    return multi_strategy_system.fuse_vectors(txt_vec, img_vec, query_text, query_image)