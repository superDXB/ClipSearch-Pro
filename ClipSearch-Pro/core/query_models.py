# core/query_models.py
"""
查询处理数据模型
定义所有查询相关的数据类
"""
from dataclasses import dataclass
from typing import Dict, Any, List

@dataclass
class QueryAnalysis:
    """查询分析结果"""
    query_type: str  # text_only, image_only, mixed
    text_complexity: float  # 0-1之间的复杂度评分
    visual_importance: float  # 0-1之间的视觉重要性
    entities: list  # 提取的关键实体
    expanded_query: str  # 扩展后的查询

@dataclass
class OptimizedParams:
    """优化后的查询参数"""
    text_weight: float
    image_weight: float
    top_k: int
    rerank: bool
    similarity_threshold: float