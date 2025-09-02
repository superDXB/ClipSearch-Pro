# core/cache/disk_cache.py
"""
实现磁盘缓存
"""
import json
import pickle
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional
import logging
import hashlib

logger = logging.getLogger(__name__)

class DiskCache:
    """基于SQLite的磁盘缓存实现"""
    
    def __init__(self, cache_dir: Path, max_size: int = 1000000):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        self.db_path = cache_dir / "disk_cache.db"
        self.max_size = max_size
        self._init_db()
        
    def _init_db(self) -> None:
        """初始化数据库"""
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS cache (
                key TEXT PRIMARY KEY,
                value BLOB,
                expiry REAL,
                category TEXT,
                access_count INTEGER DEFAULT 0,
                created_at REAL DEFAULT (datetime('now'))
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_category ON cache(category)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_expiry ON cache(expiry)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_created ON cache(created_at)")
        conn.commit()
        conn.close()
        
    def get(self, key: str) -> Optional[Any]:
        """从磁盘缓存中获取值"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute(
                "SELECT value, expiry FROM cache WHERE key = ?",
                (key,)
            )
            row = cursor.fetchone()
            
            if row:
                value_blob, expiry = row
                
                # 检查是否过期
                if expiry is None or expiry > time.time():
                    # 更新访问计数
                    cursor.execute(
                        "UPDATE cache SET access_count = access_count + 1 WHERE key = ?",
                        (key,)
                    )
                    conn.commit()
                    
                    # 反序列化值
                    try:
                        value = pickle.loads(value_blob)
                        return value
                    except (pickle.PickleError, EOFError) as e:
                        logger.error(f"反序列化缓存值失败: {e}")
                        self.delete(key)
                        return None
                else:
                    # 已过期，删除
                    self.delete(key)
                    return None
                    
            return None
            
        finally:
            conn.close()
            
    def set(self, key: str, value: Any, ttl: Optional[int] = None, category: str = "default") -> None:
        """设置磁盘缓存值"""
        # 序列化值
        try:
            value_blob = pickle.dumps(value)
        except (pickle.PickleError, TypeError) as e:
            logger.error(f"序列化缓存值失败: {e}")
            return
            
        # 计算过期时间
        expiry = time.time() + ttl if ttl else None
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # 检查是否已存在
            cursor.execute("SELECT key FROM cache WHERE key = ?", (key,))
            exists = cursor.fetchone() is not None
            
            if exists:
                # 更新现有值
                cursor.execute(
                    "UPDATE cache SET value = ?, expiry = ?, category = ? WHERE key = ?",
                    (value_blob, expiry, category, key)
                )
            else:
                # 插入新值
                cursor.execute(
                    "INSERT INTO cache (key, value, expiry, category) VALUES (?, ?, ?, ?)",
                    (key, value_blob, expiry, category)
                )
                
                # 检查是否需要清理
                self._check_and_cleanup(conn)
                
            conn.commit()
            
        finally:
            conn.close()
            
    def delete(self, key: str) -> None:
        """删除磁盘缓存值"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute("DELETE FROM cache WHERE key = ?", (key,))
            conn.commit()
        finally:
            conn.close()
            
    def clear_category(self, category: str) -> None:
        """清除特定类别的所有缓存"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # 先统计要删除的项目
            cursor.execute("SELECT COUNT(*) FROM cache WHERE category = ?", (category,))
            count = cursor.fetchone()[0]
            # 执行删除
            cursor.execute("DELETE FROM cache WHERE category = ?", (category,))
            conn.commit()
            logger.info(f"已清除类别 '{category}' 的 {count} 个缓存项")

        finally:
            conn.close()

    def clear_old_items(self, max_age_days: int = 30) -> int:
        """清除过期的缓存项"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cutoff = time.time() - (max_age_days * 24 * 3600)
            cursor.execute("DELETE FROM cache WHERE created_at < ?", (cutoff,))
            count = cursor.rowcount
            conn.commit()
            
            logger.info(f"已清除 {count} 个超过 {max_age_days} 天的缓存项")
            return count
        finally:
            conn.close()
            
    def clear(self) -> None:
        """清空磁盘缓存"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute("DELETE FROM cache")
            conn.commit()
        finally:
            conn.close()
            
    def _check_and_cleanup(self, conn: sqlite3.Connection) -> None:
        """检查并清理过期的或最不常用的缓存"""
        if conn is None:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            should_close = True
        else:
            cursor = conn.cursor()
            should_close = False
        try:
            # 首先删除过期项目
            cursor.execute("DELETE FROM cache WHERE expiry IS NOT NULL AND expiry < ?", (time.time(),))
            expired_count = cursor.rowcount

            if expired_count > 0:
                logger.info(f"已清理 {expired_count} 个过期缓存项")
            # 检查总大小
            cursor.execute("SELECT SUM(LENGTH(value)) FROM cache")
            total_size = cursor.fetchone()[0] or 0
        
            if total_size > self.max_size:
                logger.info(f"磁盘缓存大小 {total_size} 超过限制 {self.max_size}，开始清理")
            
                # 删除最不常用的项目，直到大小在限制内
                cursor.execute("""
                    SELECT key, LENGTH(value) as size 
                    FROM cache 
                    ORDER BY access_count ASC, created_at ASC
                """)
            
                deleted_size = 0
                deleted_count = 0
                for row in cursor.fetchall():
                    key, size = row
                    cursor.execute("DELETE FROM cache WHERE key = ?", (key,))
                    deleted_size += size
                    deleted_count += 1
                
                    if total_size - deleted_size <= self.max_size * 0.9:  # 清理到90%容量
                        break
                    
                
                logger.info(f"已清理 {deleted_size} 字节的缓存数据")
            if should_close:
                conn.commit()
        finally:
            if should_close:
                conn.close()
            
    def stats(self) -> dict:
        """获取磁盘缓存统计信息"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # 获取总数
            cursor.execute("SELECT COUNT(*) FROM cache")
            total_items = cursor.fetchone()[0]
            
            # 获取过期项目数
            cursor.execute("SELECT COUNT(*) FROM cache WHERE expiry IS NOT NULL AND expiry < ?", (time.time(),))
            expired_items = cursor.fetchone()[0]
            
            # 获取总大小
            cursor.execute("SELECT SUM(LENGTH(value)) FROM cache")
            total_size = cursor.fetchone()[0] or 0
            
            # 按类别统计
            cursor.execute("SELECT category, COUNT(*) FROM cache GROUP BY category")
            by_category = {}
            for row in cursor.fetchall():
                category, count, size = row
                by_category[category] = {
                    'count': count,
                    'size': size or 0
                }
            
            # 获取最常访问的项目
            cursor.execute("SELECT key, access_count FROM cache ORDER BY access_count DESC LIMIT 10")
            top_accessed = [{'key': row[0], 'access_count': row[1]} for row in cursor.fetchall()]

            return {
                'total_items': total_items,
                'expired_items': expired_items,
                'total_size': total_size,
                'by_category': by_category,
                'top_accessed': top_accessed
            }
            
        finally:
            conn.close()