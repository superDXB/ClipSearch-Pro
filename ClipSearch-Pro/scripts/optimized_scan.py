# scripts/optimized_scan.py
#!/usr/bin/env python3
"""
优化扫描脚本
使用最佳参数扫描数据集
"""
import time
from pathlib import Path
from core.clip_chinese import scan
from config.system_config import cfg

def optimized_scan():
    """使用优化参数进行扫描"""
    print("开始优化扫描...")
    
    # 设置优化参数
    folder = "data/images"
    csv_file = "data/custom-library/clean_1000_long.csv"
    
    # 记录开始时间
    start_time = time.time()
    
    # 执行扫描
    scan(folder, csv_file, force=True)
    
    # 记录结束时间
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    print(f"扫描完成! 耗时: {elapsed_time:.2f}秒")
    
    return elapsed_time

if __name__ == "__main__":
    optimized_scan()