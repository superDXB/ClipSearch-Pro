# core/metrics.py
import time
import psutil
import numpy as np
import json
import logging
from functools import wraps
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# 更新导入路径
from config.system_config import cfg

logger = logging.getLogger(__name__)
# 性能数据存储文件
PERFORMANCE_DATA_FILE = Path("cache/performance_data.json")

# 加载现有的性能数据
def _load_performance_data():
    if PERFORMANCE_DATA_FILE.exists():
        try:
            with open(PERFORMANCE_DATA_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                # 转换回 defaultdict
                data['topk_hits'] = defaultdict(list, data.get('topk_hits', {}))
                return data
        except Exception as e:
            print(f"加载性能数据失败: {e}")
    
    # 返回默认的空数据结构
    return {
        'encode_time': [],
        'search_time': [],
        'memory_usage': [],
        'cache_hits': 0,
        'cache_misses': 0,
        'topk_hits': defaultdict(list)
    }

# 保存性能数据到文件
def _save_performance_data():
    PERFORMANCE_DATA_FILE.parent.mkdir(exist_ok=True, parents=True)
    try:
        # 将 defaultdict 转换为普通字典以便序列化
        data_to_save = performance_data.copy()
        data_to_save['topk_hits'] = dict(performance_data['topk_hits'])
        
        with open(PERFORMANCE_DATA_FILE, 'w', encoding='utf-8') as f:
            json.dump(data_to_save, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"保存性能数据失败: {e}")

# 初始化性能数据
performance_data = _load_performance_data()

# 注册退出时保存数据
import atexit
atexit.register(_save_performance_data)

def perf_timer(func):
    """性能计时装饰器"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        start_mem = psutil.Process().memory_info().rss / 1024 / 1024  # MB
        
        result = func(*args, **kwargs)
        
        end_time = time.time()
        end_mem = psutil.Process().memory_info().rss / 1024 / 1024  # MB
        
        elapsed = end_time - start_time
        mem_used = end_mem - start_mem
        
        # 记录性能数据
        performance_data['encode_time'].append(elapsed)
        performance_data['memory_usage'].append(mem_used)
        
        # 如果是搜索函数，记录搜索时间
        if func.__name__.startswith('search'):
            performance_data['search_time'].append(elapsed)
            
        # 立即保存性能数据
        _save_performance_data()
            
        return result
    return wrapper

def record_cache_hit(is_hit: bool):
    """记录缓存命中情况"""
    if is_hit:
        performance_data['cache_hits'] += 1
    else:
        performance_data['cache_misses'] += 1
    _save_performance_data()

def record_topk_hit(query: str, topk: int, hits: int):
    """记录Top-K命中情况"""
    performance_data['topk_hits'][topk].append(hits)
    _save_performance_data()

def get_performance_stats():
    """获取性能统计"""
    # 确保我们使用最新的数据
    global performance_data
    performance_data = _load_performance_data()
    
    stats = {
        'timestamp': datetime.now().isoformat(),
        'encode_time': {
            'count': len(performance_data['encode_time']),
            'mean': np.mean(performance_data['encode_time']) if performance_data['encode_time'] else 0,
            'max': np.max(performance_data['encode_time']) if performance_data['encode_time'] else 0,
            'min': np.min(performance_data['encode_time']) if performance_data['encode_time'] else 0,
        },
        'search_time': {
            'count': len(performance_data['search_time']),
            'mean': np.mean(performance_data['search_time']) if performance_data['search_time'] else 0,
            'max': np.max(performance_data['search_time']) if performance_data['search_time'] else 0,
            'min': np.min(performance_data['search_time']) if performance_data['search_time'] else 0,
        },
        'memory_usage': {
            'count': len(performance_data['memory_usage']),
            'mean': np.mean(performance_data['memory_usage']) if performance_data['memory_usage'] else 0,
            'max': np.max(performance_data['memory_usage']) if performance_data['memory_usage'] else 0,
            'min': np.min(performance_data['memory_usage']) if performance_data['memory_usage'] else 0,
        },
        'cache_efficiency': {
            'hits': performance_data['cache_hits'],
            'misses': performance_data['cache_misses'],
            'ratio': performance_data['cache_hits'] / (performance_data['cache_hits'] + performance_data['cache_misses']) 
                     if (performance_data['cache_hits'] + performance_data['cache_misses']) > 0 else 0
        },
        'topk_efficiency': {}
    }
    
    # 计算Top-K效率
    for topk, hits in performance_data['topk_hits'].items():
        if hits:
            stats['topk_efficiency'][topk] = {
                'avg_hits': np.mean(hits),
                'max_hits': np.max(hits),
                'min_hits': np.min(hits)
            }
    
    return stats

def save_performance_report():
    """保存性能报告"""
    stats = get_performance_stats()
    report_path = "cache/performance_report.json"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    return report_path

def mem_mb():
    """获取当前内存使用量(MB)"""
    return psutil.Process().memory_info().rss / 1024 / 1024

def clear_performance_data():
    """清空性能数据"""
    global performance_data
    performance_data = {
        'encode_time': [],
        'search_time': [],
        'memory_usage': [],
        'cache_hits': 0,
        'cache_misses': 0,
        'topk_hits': defaultdict(list)
    }
    _save_performance_data()
    print("性能数据已清空")