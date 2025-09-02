# core/cache/invalidation_strategy.py
"""
实现缓存失效策略 
"""
import time
import hashlib
from pathlib import Path
from typing import Set, Dict, Any
import logging
import threading

logger = logging.getLogger(__name__)

class CacheInvalidationStrategy:
    def __init__(self, cache):
        self.cache = cache
        self.file_hashes: Dict[str, str] = {}  # 文件路径 -> 内容哈希
        self.dependency_graph: Dict[str, Set[str]] = {}  # 文件路径 -> 缓存键集合
        self.ttl_settings: Dict[str, int] = {
            "image": 24 * 3600,  # 图片缓存24小时
            "text": 7 * 24 * 3600,  # 文本缓存7天
            "model": 30 * 24 * 3600  # 模型缓存30天
        }
        
        # 添加定期检查线程
        self._stop_event = threading.Event()
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        
    def _monitor_loop(self):
        """定期检查文件变化的循环"""
        while not self._stop_event.is_set():
            try:
                time.sleep(300)  # 每5分钟检查一次
                self.check_all_files()
            except Exception as e:
                logger.error(f"文件监控循环错误: {e}")
                
    def stop_monitoring(self):
        """停止文件监控"""
        self._stop_event.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)
            
    def check_all_files(self) -> int:
        """检查所有已注册文件的变更，返回失效的缓存项数量"""
        invalidated_count = 0
        for file_path in list(self.dependency_graph.keys()):
            path_obj = Path(file_path)
            if self.check_and_invalidate(path_obj):
                invalidated_count += 1
        return invalidated_count
        
    def setup_file_watcher(self, directory: Path):
        """设置文件系统监视器（可选实现）"""
        # 这里可以集成 watchdog 等库来实现文件系统监视
        # 目前我们先实现基于查询的失效检查
        pass
        
    def register_file_dependency(self, file_path: Path, cache_keys: Set[str]):
        """注册文件到缓存键的依赖关系"""
        file_str = str(file_path.resolve())
        
        if file_str not in self.dependency_graph:
            self.dependency_graph[file_str] = set()
            
        self.dependency_graph[file_str].update(cache_keys)
        
        # 初始计算文件哈希
        if file_path.exists():
            self.file_hashes[file_str] = self._compute_file_hash(file_path)
            
    def check_and_invalidate(self, file_path: Path) -> bool:
        """检查文件是否变化，如果变化则失效相关缓存"""
        file_str = str(file_path.resolve())
        
        if not file_path.exists():
            # 文件不存在，失效所有依赖的缓存
            self._invalidate_for_file(file_path)
            return True
            
        current_hash = self._compute_file_hash(file_path)
        previous_hash = self.file_hashes.get(file_str)
        
        if previous_hash is None:
            # 新文件，记录哈希但不失效缓存
            self.file_hashes[file_str] = current_hash
            return False
            
        if current_hash != previous_hash:
            # 文件已修改，失效相关缓存
            self.file_hashes[file_str] = current_hash
            self._invalidate_for_file(file_path)
            return True
            
        return False
        
    def _compute_file_hash(self, file_path: Path) -> str:
        """计算文件内容的哈希值"""
        hasher = hashlib.sha256()  # 使用更安全的SHA256
        
        try:
            with open(file_path, 'rb') as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hasher.update(chunk)
            return hasher.hexdigest()
        except IOError as e:
            logger.error(f"计算文件哈希失败: {e}")
            return ""
            
    def _invalidate_for_file(self, file_path: Path):
        """失效与文件相关的所有缓存"""
        file_str = str(file_path.resolve())
        
        if file_str in self.dependency_graph:
            logger.info(f"文件 {file_path.name} 已修改，失效相关缓存")
            for cache_key in self.dependency_graph[file_str]:
                self.cache.delete(cache_key)
                
    def check_ttl(self, cache_key: str, category: str) -> bool:
        """检查缓存项是否过期"""
        # 这里需要扩展缓存实现以支持TTL
        # 目前先返回False（未过期）
        return False
        
    def get_file_hash(self, file_path: Path) -> str:
        """获取文件的当前哈希值"""
        file_str = str(file_path.resolve())
        return self.file_hashes.get(file_str, "")