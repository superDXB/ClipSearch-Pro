# core/cache/multi_level_cache.py
"""
实现多级缓存管理器
"""
import time
from typing import Any, Optional
import logging
from pathlib import Path

from .memory_cache import MemoryCache
from .disk_cache import DiskCache

logger = logging.getLogger(__name__)

class MultiLevelCache:
    """多级缓存管理器（内存 + 磁盘）"""
    
    def __init__(self, cache_dir: Path, memory_size: int = 10000, disk_size: int = 1000000):
        self.memory_cache = MemoryCache(maxsize=memory_size)
        self.disk_cache = DiskCache(cache_dir, max_size=disk_size)
        self.cache_dir = cache_dir
        self._hits = {'memory': 0, 'disk': 0, 'miss': 0}
        
    def get(self, key: str, category: str = "default") -> Optional[Any]:
        """从多级缓存中获取值"""
        # 首先尝试内存缓存
        value = self.memory_cache.get(key)
        if value is not None:
            self._hits['memory'] += 1
            logger.debug(f"内存缓存命中: {key}")
            return value
            
        # 然后尝试磁盘缓存
        value = self.disk_cache.get(key)
        if value is not None:
            self._hits['disk'] += 1
            logger.debug(f"磁盘缓存命中: {key}")
            # 回填到内存缓存
            self.memory_cache.set(key, value)
            return value
            
        # 缓存未命中
        self._hits['miss'] += 1
        logger.debug(f"缓存未命中: {key}")
        return None
        
    def set(self, key: str, value: Any, ttl: Optional[int] = None, category: str = "default") -> None:
        """设置多级缓存值"""
        # 设置内存缓存
        self.memory_cache.set(key, value, ttl)
        
        # 设置磁盘缓存
        self.disk_cache.set(key, value, ttl, category)
        
    def delete(self, key: str) -> None:
        """删除多级缓存值"""
        self.memory_cache.delete(key)
        self.disk_cache.delete(key)
        
    def clear_category(self, category: str) -> None:
        """清除特定类别的所有缓存"""
        self.memory_cache.clear()  # 简单实现：清空所有内存缓存
        self.disk_cache.clear_category(category)
        
    def clear(self) -> None:
        """清空所有缓存"""
        self.memory_cache.clear()
        self.disk_cache.clear()
        
    def stats(self) -> dict:
        """获取多级缓存统计信息"""
        memory_stats = self.memory_cache.stats()
        disk_stats = self.disk_cache.stats()
        
        total_requests = sum(self._hits.values())
        hit_rate = (self._hits['memory'] + self._hits['disk']) / total_requests if total_requests > 0 else 0
        
        return {
            'memory': memory_stats,
            'disk': disk_stats,
            'hits': self._hits,
            'total_requests': total_requests,
            'hit_rate': hit_rate
        }
    
    def save(self) -> None:
        """保存缓存状态（主要是磁盘缓存）"""
        # 磁盘缓存使用SQLite，不需要额外保存操作
        # 但我们可以在这里执行一些清理操作
        self.disk_cache._check_and_cleanup()
        logger.info("缓存状态已保存")