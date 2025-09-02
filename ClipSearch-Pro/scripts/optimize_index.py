# scripts/optimize_index.py
#!/usr/bin/env python3
"""
索引优化脚本
定期运行以优化索引性能
"""
import argparse
import logging
from pathlib import Path
import sys
import faiss

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.index_manager import index_manager
from config.system_config import cfg

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def optimize_index():
    """优化索引"""
    logger.info("开始优化索引")
    
    # 重新训练索引
    index_manager.retrain_index()
    
    # 尝试压缩索引
    try:
        if hasattr(index_manager.index, 'merge_ondisk'):
            # 如果有磁盘上的索引，进行合并优化
            temp_path = Path("cache/faiss_compact.index")
            faiss.write_index(index_manager.index, str(temp_path))
            compact_index = faiss.read_index(str(temp_path))
            compact_index.merge_ondisk()
            faiss.write_index(compact_index, str(cfg.index_path))
            logger.info("索引压缩完成")
    except Exception as e:
        logger.warning(f"索引压缩失败: {e}")
    
    logger.info("索引优化完成")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="优化FAISS索引")
    parser.add_argument("--cron", action="store_true", help="作为定时任务运行")
    args = parser.parse_args()
    
    optimize_index()