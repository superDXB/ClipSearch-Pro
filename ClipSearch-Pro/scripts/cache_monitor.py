# scripts/cache_monitor.py
#!/usr/bin/env python3
"""
缓存监控脚本
定期检查缓存状态并生成报告
"""
import time
import json
from pathlib import Path
from core.unified_cache import unified_cache

def monitor_cache():
    """监控缓存状态"""
    report_file = Path("cache/cache_report.json")
    report_file.parent.mkdir(exist_ok=True, parents=True)
    
    while True:
        try:
            stats = unified_cache.stats()
            
            # 添加时间戳
            stats['timestamp'] = time.time()
            stats['date'] = time.strftime("%Y-%m-%d %H:%M:%S")
            
            # 保存报告
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(stats, f, indent=2, ensure_ascii=False)
                
            print(f"缓存报告已生成: {stats['date']}")
            print(f"  总项目: {stats['total_items']}, 命中率: {stats['hit_rate']:.2%}")
            
        except Exception as e:
            print(f"生成缓存报告失败: {e}")
            
        # 每5分钟检查一次
        time.sleep(300)

if __name__ == "__main__":
    monitor_cache()