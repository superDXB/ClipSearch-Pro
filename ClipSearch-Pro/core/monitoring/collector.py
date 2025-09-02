# core/monitoring/collector.py
"""
监控数据收集器
"""
import time
import psutil
import GPUtil
from datetime import datetime
from typing import Dict, List, Any
from threading import Thread, Event
import logging

from .models import QueryMetrics, SystemMetrics, CacheMetrics
from config.system_config import cfg

logger = logging.getLogger(__name__)

class MetricsCollector:
    def __init__(self):
        self.query_metrics: List[QueryMetrics] = []
        self.system_metrics: List[SystemMetrics] = []
        self.cache_metrics: List[CacheMetrics] = []
        self.index_metrics: List[Dict[str, Any]] = []

        self._stop_event = Event()
        self._collection_thread = None
        
        self._add_test_data()

    def _add_test_data(self):
        """添加测试数据以验证图表工作"""
        from datetime import datetime, timedelta
        
        # 添加一些系统指标测试数据
        now = datetime.now()
        for i in range(10):
            timestamp = now - timedelta(minutes=10-i)
            self.system_metrics.append(SystemMetrics(
                memory_usage=30 + i * 5,
                cpu_usage=20 + i * 3,
                gpu_usage=10 + i * 2,
                disk_usage=40 + i * 4,
                timestamp=timestamp
            ))
        
        # 添加一些缓存指标测试数据
        for i in range(10):
            timestamp = now - timedelta(minutes=10-i)
            self.cache_metrics.append(CacheMetrics(
                hits=50 + i * 10,
                misses=20 + i * 5,
                size=1000 + i * 100,
                memory_size=500 + i * 50,
                disk_size=500 + i * 50,
                timestamp=timestamp
            ))
        
        # 添加一些查询指标测试数据
        for i in range(10):
            timestamp = now - timedelta(minutes=10-i)
            self.query_metrics.append(QueryMetrics(
                query_id=f"test_query_{i}",
                query_type="text_only",
                processing_time=0.1 + i * 0.05,
                cache_hit=(i % 2 == 0),
                result_count=5 + i,
                timestamp=timestamp
            ))
            
    def start_collection(self):
        """开始收集系统指标"""
        if self._collection_thread and self._collection_thread.is_alive():
            logger.warning("指标收集已在运行")
            return
            
        self._stop_event.clear()
        self._collection_thread = Thread(target=self._collection_loop, daemon=True)
        self._collection_thread.start()
        logger.info("开始收集系统指标")
        
    def stop_collection(self):
        """停止收集系统指标"""
        self._stop_event.set()
        if self._collection_thread:
            self._collection_thread.join(timeout=5)
        logger.info("停止收集系统指标")
        
    def _collection_loop(self):
        """系统指标收集循环"""
        while not self._stop_event.is_set():
            try:
                # 收集系统指标
                system_metrics = self._collect_system_metrics()
                self.system_metrics.append(system_metrics)
                
                # 收集缓存指标
                cache_metrics = self._collect_cache_metrics()
                self.cache_metrics.append(cache_metrics)

                # 收集索引指标
                index_metrics = self._collect_index_metrics()
                index_metrics['timestamp'] = datetime.now()
                self.index_metrics.append(index_metrics)

                
                # 限制历史数据大小
                self._trim_old_data()
                
            except Exception as e:
                logger.error(f"指标收集错误: {e}")
                
            # 每5秒收集一次
            self._stop_event.wait(5)
            
    def _collect_system_metrics(self) -> SystemMetrics:
        """收集系统资源指标"""
        # 内存使用
        memory = psutil.virtual_memory()
        memory_usage = memory.percent
        
        # CPU使用
        cpu_usage = psutil.cpu_percent()
        
        # GPU使用（如果可用）
        gpu_usage = 0.0
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                gpu_usage = sum(gpu.load * 100 for gpu in gpus) / len(gpus)
        except Exception:
            pass  # GPU监控是可选的
            
        # 磁盘使用
        disk = psutil.disk_usage('/')
        disk_usage = disk.percent
        
        return SystemMetrics(
            memory_usage=memory_usage,
            cpu_usage=cpu_usage,
            gpu_usage=gpu_usage,
            disk_usage=disk_usage
        )
        
    def _collect_cache_metrics(self) -> CacheMetrics:
        """收集缓存性能指标"""
        from ..unified_cache import unified_cache
        
        stats = unified_cache.stats()
        
        return CacheMetrics(
            hits=stats['hits'],
            misses=stats['misses'],
            size=stats['total_items'],
            memory_size=stats.get('memory_size', 0),
            disk_size=stats.get('disk_size', 0)
        )
        
    def _trim_old_data(self):
        """修剪旧数据，保持合理的历史记录大小"""
        max_history = 1000  # 最多保存1000条记录
        
        if len(self.system_metrics) > max_history:
            self.system_metrics = self.system_metrics[-max_history:]
            
        if len(self.cache_metrics) > max_history:
            self.cache_metrics = self.cache_metrics[-max_history:]
            
        if len(self.query_metrics) > max_history:
            self.query_metrics = self.query_metrics[-max_history:]
            
    def record_query(self, metrics: QueryMetrics):
        """记录查询性能指标"""
        self.query_metrics.append(metrics)
        self._trim_old_data()

    def generate_test_data(self, minutes=10):
        """生成测试数据以验证图表工作"""
        from datetime import datetime, timedelta
        import random
        
        now = datetime.now()
        
        # 清除现有数据
        self.system_metrics.clear()
        self.cache_metrics.clear()
        self.query_metrics.clear()
        
        # 生成系统指标测试数据
        for i in range(minutes):
            timestamp = now - timedelta(minutes=minutes-i)
            self.system_metrics.append(SystemMetrics(
                memory_usage=random.uniform(30, 80),
                cpu_usage=random.uniform(20, 70),
                gpu_usage=random.uniform(10, 50) if random.random() > 0.3 else 0,
                disk_usage=random.uniform(40, 90),
                timestamp=timestamp
            ))
        
        # 生成缓存指标测试数据
        for i in range(minutes):
            timestamp = now - timedelta(minutes=minutes-i)
            hits = random.randint(50, 200)
            misses = random.randint(20, 100)
            self.cache_metrics.append(CacheMetrics(
                hits=hits,
                misses=misses,
                size=random.randint(1000, 5000),
                memory_size=random.randint(500, 2000),
                disk_size=random.randint(500, 3000),
                timestamp=timestamp
            ))
        
        # 生成查询指标测试数据
        query_types = ["text_only", "image_only", "mixed"]
        for i in range(minutes * 2):  # 更多的查询数据
            timestamp = now - timedelta(minutes=random.randint(1, minutes))
            self.query_metrics.append(QueryMetrics(
                query_id=f"test_query_{i}",
                query_type=random.choice(query_types),
                processing_time=random.uniform(0.1, 2.0),
                cache_hit=random.random() > 0.5,
                result_count=random.randint(1, 10),
                timestamp=timestamp
            ))
        
        logger.info(f"已生成 {minutes} 分钟的测试数据")
        
    def get_recent_metrics(self, minutes: int = 5) -> Dict[str, Any]:
        """获取最近几分钟的指标"""
        cutoff = datetime.now().timestamp() - (minutes * 60)
        
        recent_queries = [
            m for m in self.query_metrics 
            if m.timestamp.timestamp() > cutoff
        ]
        
        recent_system = [
            m for m in self.system_metrics 
            if m.timestamp.timestamp() > cutoff
        ]
        
        recent_cache = [
            m for m in self.cache_metrics 
            if m.timestamp.timestamp() > cutoff
        ]

        recent_index = [
            m for m in self.index_metrics 
            if m['timestamp'].timestamp() > cutoff
        ]

        
        return {
            'queries': recent_queries,
            'system': recent_system,
            'cache': recent_cache,
            'index': recent_index 
        }
    
    def _collect_index_metrics(self) -> Dict[str, Any]:
        """收集索引性能指标"""
        try:
            from ..index_manager import index_manager
            
            # 获取索引统计信息
            index_stats = index_manager.get_stats()
            
            # 获取索引文件大小
            index_size = 0
            if cfg.index_path.exists():
                index_size = cfg.index_path.stat().st_size
            
            # 估算内存占用
            memory_usage = 0
            if index_stats.get("total_vectors", 0) > 0 and index_stats.get("dimension", 0) > 0:
                # 简单估算：每个向量4字节 * 向量数量 * 维度
                memory_usage = index_stats["total_vectors"] * index_stats["dimension"] * 4
            
            return {
                "total_vectors": index_stats.get("total_vectors", 0),
                "index_size": index_size,
                "memory_usage": memory_usage,
                "is_trained": index_stats.get("is_trained", True),
                "index_type": index_stats.get("index_type", "unknown"),
                "vectors_since_training": index_stats.get("vectors_since_training", 0),
                "optimization_in_progress": index_stats.get("optimization_in_progress", False)
            }
        except Exception as e:
            logger.error(f"收集索引指标失败: {e}")
            return {}