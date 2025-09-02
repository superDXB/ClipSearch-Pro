# core/cache/cache_monitor.py
"""
实现缓存监控
"""
import time
import threading
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

class CacheMonitor:
    """缓存性能监控器"""
    
    def __init__(self, cache, interval: int = 300):
        self.cache = cache
        self.interval = interval
        self.stats_history = []
        self._stop_event = threading.Event()
        self._monitor_thread = None
        
    def start_monitoring(self) -> None:
        """开始监控缓存性能"""
        if self._monitor_thread and self._monitor_thread.is_alive():
            logger.warning("监控线程已在运行")
            return
            
        self._stop_event.clear()
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        logger.info(f"开始缓存性能监控，间隔: {self.interval}秒")
        
    def stop_monitoring(self) -> None:
        """停止监控缓存性能"""
        self._stop_event.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)
        logger.info("停止缓存性能监控")
        
    def _monitor_loop(self) -> None:
        """监控循环"""
        while not self._stop_event.is_set():
            try:
                stats = self.cache.stats()
                self.stats_history.append({
                    'timestamp': time.time(),
                    'stats': stats
                })
                
                # 保留最近24小时的数据
                cutoff = time.time() - 24 * 3600
                self.stats_history = [s for s in self.stats_history if s['timestamp'] > cutoff]
                
                # 记录性能日志
                logger.info(
                    f"缓存统计 - 命中率: {stats['hit_rate']:.2%}, "
                    f"内存使用: {stats['memory']['size']}/{stats['memory']['maxsize']}, "
                    f"磁盘大小: {stats['disk']['total_size']}字节"
                )
                
            except Exception as e:
                logger.error(f"监控循环错误: {e}")
                
            # 等待下一次监控
            self._stop_event.wait(self.interval)
            
    def get_report(self) -> Dict[str, Any]:
        """生成缓存性能报告"""
        if not self.stats_history:
            return {}
            
        # 计算平均命中率
        hit_rates = [s['stats']['hit_rate'] for s in self.stats_history]
        avg_hit_rate = sum(hit_rates) / len(hit_rates) if hit_rates else 0
        
        # 获取最新统计
        latest = self.stats_history[-1]['stats'] if self.stats_history else {}
        
        # 生成建议
        recommendations = []
        if avg_hit_rate < 0.6:
            recommendations.append("考虑增加缓存大小或优化缓存键设计")
        if latest.get('memory', {}).get('size', 0) >= latest.get('memory', {}).get('maxsize', 1) * 0.9:
            recommendations.append("内存缓存接近容量限制，考虑增加内存缓存大小")
            
        return {
            'timestamp': time.time(),
            'avg_hit_rate': avg_hit_rate,
            'latest_stats': latest,
            'history_size': len(self.stats_history),
            'recommendations': recommendations
        }