# core/unified_cache.py
import os
import pickle
import hashlib
import time
import logging
from pathlib import Path
from functools import lru_cache
import numpy as np

from .metrics import record_cache_hit
from .cache.invalidation_strategy import CacheInvalidationStrategy
from config.system_config import cfg

logger = logging.getLogger(__name__)

class UnifiedCache:
    def __init__(self, cache_file=cfg.db_path.parent / "unified_cache.pkl", maxsize=cfg.cache_maxsize):
        self.cache_file = Path(cache_file)
        self.maxsize = maxsize
        self.cache = {}
        self.access_order = []  # 记录访问顺序，用于LRU淘汰
        self.hits = 0  # 命中次数
        self.misses = 0  # 未命中次数
        self.invalidator = CacheInvalidationStrategy(self)  # 添加失效策略实例
        
        # 添加基于内容的键生成缓存
        self.key_cache = {}
        
        # 尝试转换旧格式缓存
        self.convert_old_cache_format()

        self._load()
    
    def _generate_content_based_key(self, content_type, content):
        """基于内容生成缓存键，而不是基于路径"""
        if content_type == "image":
            path = Path(content)
            if not path.exists():
                return f"image:{hash(str(content))}"
            
            # 计算文件内容哈希
            try:
                hasher = hashlib.sha256()
                with open(path, 'rb') as f:
                    for chunk in iter(lambda: f.read(4096), b""):
                        hasher.update(chunk)
                content_hash = hasher.hexdigest()
                key = f"image:{content_hash}"
                
                # 存储路径到键的映射，同时存储文件的修改时间
                path_str = str(path.resolve())
                mtime = path.stat().st_mtime
                self.key_cache[path_str] = (key, mtime)
                
                return key
            except Exception as e:
                logger.warning(f"计算文件哈希失败 {path}: {e}")
                # 回退到路径和修改时间
                mtime = path.stat().st_mtime
                return f"image:{path_str}_{mtime}"
        else:
            # 文本内容直接使用哈希
            text_hash = hashlib.md5(str(content).encode()).hexdigest()
            return f"text:{text_hash}"
    
    # 添加文件依赖注册方法
    def register_file_dependency(self, file_path: Path, cache_key: str):
        """注册文件依赖关系"""
        self.invalidator.register_file_dependency(file_path, {cache_key})

    # 添加文件变化检查方法
    def check_file_change(self, file_path: Path) -> bool:
        """检查文件是否变化，如果变化则失效相关缓存"""
        return self.invalidator.check_and_invalidate(file_path)
    
    def _load(self):
        """加载缓存"""
        self.cache_file.parent.mkdir(exist_ok=True, parents=True)
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "rb") as f:
                    data = pickle.load(f)
                    
                # 检查数据格式
                if isinstance(data, dict) and 'cache' in data:
                    # 新格式：包含缓存数据和统计信息
                    self.cache = data['cache']
                    self.hits = data.get('hits', 0)
                    self.misses = data.get('misses', 0)
                    self.access_order = data.get('access_order', [])
                    print(f"加载新格式缓存，大小: {len(self.cache)}")
                else:
                    # 旧格式：只有缓存数据
                    self.cache = data
                    self.hits = 0
                    self.misses = 0
                    self.access_order = []
                    print(f"加载旧格式缓存，大小: {len(self.cache)}")
                    # 自动转换为新格式
                    self._save()
                    
            except Exception as e:
                print(f"加载缓存失败: {e}")
                self.cache = {}
                self.hits = 0
                self.misses = 0
                self.access_order = []
        else:
            self.cache = {}
            self.hits = 0
            self.misses = 0
            self.access_order = []

    def convert_old_cache_format(self):
        """将旧格式缓存转换为新格式"""
        if not self.cache_file.exists():
            return False
            
        try:
            with open(self.cache_file, "rb") as f:
                data = pickle.load(f)
                
            # 如果是旧格式（只有缓存数据），转换为新格式
            if not (isinstance(data, dict) and 'cache' in data):
                new_data = {
                    'cache': data,
                    'hits': 0,
                    'misses': 0,
                    'access_order': []
                }
                
                with open(self.cache_file, "wb") as f:
                    pickle.dump(new_data, f)
                    
                print("已将旧格式缓存转换为新格式")
                return True
                
        except Exception as e:
            print(f"转换缓存格式失败: {e}")
            
        return False

    def _save(self):
        """保存缓存"""
        try:
            # 使用新格式保存：包含缓存数据和统计信息
            data = {
                'cache': self.cache,
                'hits': self.hits,
                'misses': self.misses,
                'access_order': self.access_order
            }
            with open(self.cache_file, "wb") as f:
                pickle.dump(data, f)
        except Exception as e:
            print(f"保存缓存失败: {e}")
    
    def _get_key(self, content_type, content):
        """生成缓存键 - 使用基于内容的新方法"""
        return self._generate_content_based_key(content_type, content)
    
    def get(self, content_type, content):
        """获取缓存项 - 添加基于内容的键生成"""
        key = self._get_key(content_type, content)

        # 添加调试信息
        logger.debug(f"查找缓存键: {key}")

        if key in self.cache:
            # 对于图片，检查文件是否已修改
            if content_type == "image":
                path = Path(content)
                if path.exists():
                    # 检查文件修改时间
                    path_str = str(path.resolve())
                    current_mtime = path.stat().st_mtime
                    
                    # 如果我们在key_cache中有这个路径的记录，检查修改时间
                    if path_str in self.key_cache:
                        cached_key, cached_mtime = self.key_cache[path_str]
                        if current_mtime != cached_mtime:
                            # 文件已修改，重新计算键
                            new_key = self._generate_content_based_key(content_type, content)
                            if new_key != key:
                                # 文件已修改，失效缓存
                                self.cache.pop(key, None)
                                if key in self.access_order:
                                    self.access_order.remove(key)
                                self.misses += 1
                                logger.debug(f"图片已修改，缓存失效: {key}")
                                return None
                    
            # 更新访问顺序（LRU）
            if key in self.access_order:
                self.access_order.remove(key)
            self.access_order.append(key)

            self.hits += 1  # 记录命中
            logger.debug(f"缓存命中: {key}")
            return self.cache[key]
    
        self.misses += 1  # 记录未命中
        logger.debug(f"缓存未命中: {key}")
        return None
    
    def set(self, content_type, content, value):
        """设置缓存项 - 添加文件依赖注册"""
        key = self._get_key(content_type, content)
        
        if len(self.cache) >= self.maxsize:
            self._evict_oldest()
        
        self.cache[key] = value
        
        # 注册文件依赖（如果是图片）
        if content_type == "image":
            path = Path(content)
            if path.exists():
                self.cache[f"_mtime_{key}"] = path.stat().st_mtime
                # 注册文件依赖
                self.register_file_dependency(path, key)
        
        if len(self.cache) % 100 == 0:
            self._save()

    def delete(self, key):
        """删除指定的缓存项"""
        if key in self.cache:
            del self.cache[key]
            # 同时删除相关的修改时间记录
            mtime_key = f"_mtime_{key}"
            if mtime_key in self.cache:
                del self.cache[mtime_key]
            
            # 从访问顺序中移除
            if key in self.access_order:
                self.access_order.remove(key)
            
            logger.debug(f"已删除缓存项: {key}")
    
    def _evict_oldest(self):
        """删除最旧的缓存项"""
        if not self.cache:
            return
        
        oldest_key = next(iter(self.cache.keys()))
        self.cache.pop(oldest_key, None)
        
        if f"_mtime_{oldest_key}" in self.cache:
            self.cache.pop(f"_mtime_{oldest_key}", None)
    
    def save(self):
        """显式保存缓存"""
        self._save()
        
    def clear(self):
        """清空缓存"""
        self.cache.clear()
        self.key_cache.clear()
        self.hits = 0  # 重置命中次数
        self.misses = 0  # 重置未命中次数
        self._save()
        print("缓存已清空")
        
    def stats(self):
        """获取缓存统计信息 - 添加键缓存统计"""
        total_requests = self.hits + self.misses
        hit_rate = self.hits / total_requests if total_requests > 0 else 0
        stats = {
            "total_items": len(self.cache),
            "image_items": 0,
            "text_items": 0,
            "mtime_entries": 0,
            "key_cache_size": len(self.key_cache),
            "hits": self.hits,
            "misses": self.misses,
            "total_requests": total_requests,
            "hit_rate": hit_rate
        }
        
        for key in self.cache.keys():
            if key.startswith("image:"):
                stats["image_items"] += 1
            elif key.startswith("text:"):
                stats["text_items"] += 1
            elif key.startswith("_mtime_"):
                stats["mtime_entries"] += 1
        
        return stats

# 全局缓存实例
unified_cache = UnifiedCache()
