# scripts/cleanup.py
#!/usr/bin/env python3
"""
清理环境和缓存脚本
"""
import shutil
from pathlib import Path
import sqlite3

def cleanup_environment():
    """清理所有缓存和索引文件"""
    # 清理缓存目录
    cache_dir = Path("cache")
    if cache_dir.exists():
        print(f"清理缓存目录: {cache_dir}")
        shutil.rmtree(cache_dir)
        cache_dir.mkdir(exist_ok=True)
    
    # 清理日志目录
    log_dir = Path("logs")
    if log_dir.exists():
        print(f"清理日志目录: {log_dir}")
        shutil.rmtree(log_dir)
        log_dir.mkdir(exist_ok=True)
    
    # 清理模型缓存（如果有）
    model_cache = Path("__pycache__")
    if model_cache.exists():
        print(f"清理Python缓存: {model_cache}")
        shutil.rmtree(model_cache)
    
    # 清理核心模块缓存
    core_cache = Path("core/__pycache__")
    if core_cache.exists():
        print(f"清理核心模块缓存: {core_cache}")
        shutil.rmtree(core_cache)
    
    # 清理配置模块缓存
    config_cache = Path("config/__pycache__")
    if config_cache.exists():
        print(f"清理配置模块缓存: {config_cache}")
        shutil.rmtree(config_cache)
    
    print("环境清理完成!")

if __name__ == "__main__":
    cleanup_environment()