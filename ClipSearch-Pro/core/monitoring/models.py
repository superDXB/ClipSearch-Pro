# core/monitoring/models.py
"""
监控数据模型
"""
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Any
import numpy as np

@dataclass
class QueryMetrics:
    """查询性能指标"""
    query_id: str
    query_type: str
    processing_time: float
    cache_hit: bool
    result_count: int
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()

@dataclass
class SystemMetrics:
    """系统资源指标"""
    memory_usage: float  # MB
    cpu_usage: float     # %
    gpu_usage: float     # % (如果可用)
    disk_usage: float    # %
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()

@dataclass
class CacheMetrics:
    """缓存性能指标"""
    hits: int
    misses: int
    size: int
    memory_size: int
    disk_size: int
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
    
    @property
    def hit_rate(self) -> float:
        if self.hits + self.misses == 0:
            return 0.0
        return self.hits / (self.hits + self.misses)