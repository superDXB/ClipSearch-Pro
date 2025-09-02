# core/cache/advanced_key_generator.py
"""
改进缓存键生成策略
"""
import hashlib
from pathlib import Path
from typing import Union
import logging

logger = logging.getLogger(__name__)

class AdvancedKeyGenerator:
    def __init__(self):
        self.key_cache = {}  # 路径->哈希的映射，避免重复计算
        
    def generate_key(self, content_type: str, content: Union[str, Path]) -> str:
        """生成更健壮的缓存键"""
        if content_type == "image":
            return self._generate_image_key(content)
        else:  # text
            return self._generate_text_key(content)
    
    def _generate_image_key(self, image_path: Path) -> str:
        """为图像生成基于内容的缓存键"""
        path_str = str(image_path.resolve())
        
        # 检查是否已有缓存
        if path_str in self.key_cache:
            return self.key_cache[path_str]
            
        try:
            # 计算文件内容哈希
            file_hash = self._compute_file_hash(image_path)
            key = f"image:{file_hash}"
            self.key_cache[path_str] = key
            return key
        except Exception as e:
            logger.warning(f"无法计算文件哈希 {image_path}: {e}")
            # 回退到路径和修改时间
            mtime = image_path.stat().st_mtime if image_path.exists() else 0
            return f"image:{path_str}_{mtime}"
    
    def _generate_text_key(self, text: str) -> str:
        """为文本生成缓存键"""
        # 简单文本使用哈希
        text_hash = hashlib.md5(text.encode('utf-8')).hexdigest()
        return f"text:{text_hash}"
    
    def _compute_file_hash(self, file_path: Path) -> str:
        """计算文件内容哈希"""
        hasher = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    
    def clear_key_cache(self):
        """清空键缓存"""
        self.key_cache.clear()