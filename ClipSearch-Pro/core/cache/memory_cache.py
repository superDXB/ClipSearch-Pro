# core/cache/memory_cache.py
"""
实现内存缓存
"""
import threading
import time
from collections import OrderedDict
from typing import Any, Optional
import logging

logger = logging.getLogger(__name__)

class MemoryCache:
    """基于LRU策略的内存缓存实现"""
    
    def __init__(self, maxsize: int = 10000):
        self.maxsize = maxsize
        self._cache = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._size = 0
        
    def get(self, key: str) -> Optional[Any]:
        """从缓存中获取值"""
        with self._lock:
            if key in self._cache:
                value, expiry = self._cache[key]
                if expiry is None or expiry > time.time():
                    # 移动到最后，表示最近使用
                    self._cache.move_to_end(key)
                    self._hits += 1
                    return value
                else:
                    # 已过期，删除
                    del self._cache[key]
                    self._size -= 1
                    
            self._misses += 1
            return None
            
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """设置缓存值"""
        with self._lock:
            # 如果键已存在，先删除以更新大小
            if key in self._cache:
                del self._cache[key]
                self._size -= 1
                
            # 检查是否需要淘汰旧数据
            if self._size >= self.maxsize:
                self._evict()
                
            # 计算过期时间
            expiry = time.time() + ttl if ttl else None
            
            # 存储值
            self._cache[key] = (value, expiry)
            self._size += 1
            
    def delete(self, key: str) -> None:
        """删除缓存值"""
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                self._size -= 1
                
    def clear(self) -> None:
        """清空缓存"""
        with self._lock:
            self._cache.clear()
            self._size = 0
            self._hits = 0
            self._misses = 0
            self._evictions = 0
            
    def _evict(self) -> None:
        """淘汰最久未使用的项目"""
        if self._cache:
            # 弹出第一个项目（最久未使用）
            key, _ = self._cache.popitem(last=False)
            self._size -= 1
            self._evictions += 1
            logger.debug(f"淘汰缓存项: {key}")
            
    def stats(self) -> dict:
        """获取缓存统计信息"""
        with self._lock:
            total = self._hits + self._misses
            hit_rate = self._hits / total if total > 0 else 0
            
            return {
                'hits': self._hits,
                'misses': self._misses,
                'hit_rate': hit_rate,
                'size': self._size,
                'maxsize': self.maxsize,
                'evictions': self._evictions
            }