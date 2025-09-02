# core/monitoring/analyzer.py
"""
性能数据分析器
"""
from datetime import datetime, timedelta
from typing import Dict, List, Any
import numpy as np

from .models import QueryMetrics, SystemMetrics, CacheMetrics

class PerformanceAnalyzer:
    def __init__(self, collector):
        self.collector = collector
        
    def analyze_performance(self, time_window: int = 60) -> Dict[str, Any]:
        """分析指定时间窗口内的性能"""
        metrics = self.collector.get_recent_metrics(time_window // 60)
        
        return {
            'query_analysis': self._analyze_queries(metrics['queries']),
            'system_analysis': self._analyze_system(metrics['system']),
            'cache_analysis': self._analyze_cache(metrics['cache']),
            'recommendations': self._generate_recommendations(metrics)
        }
        
    def _analyze_queries(self, queries: List[QueryMetrics]) -> Dict[str, Any]:
        """分析查询性能"""
        if not queries:
            return {'count': 0, 'avg_time': 0, 'cache_hit_rate': 0}
            
        processing_times = [q.processing_time for q in queries]
        cache_hits = sum(1 for q in queries if q.cache_hit)
        
        return {
            'count': len(queries),
            'avg_time': np.mean(processing_times),
            'max_time': np.max(processing_times),
            'min_time': np.min(processing_times),
            'cache_hit_rate': cache_hits / len(queries) if queries else 0,
            'by_type': self._group_queries_by_type(queries)
        }
        
    def _group_queries_by_type(self, queries: List[QueryMetrics]) -> Dict[str, Any]:
        """按类型分组查询"""
        by_type = {}
        for query in queries:
            if query.query_type not in by_type:
                by_type[query.query_type] = []
            by_type[query.query_type].append(query)
            
        result = {}
        for qtype, qlist in by_type.items():
            times = [q.processing_time for q in qlist]
            cache_hits = sum(1 for q in qlist if q.cache_hit)
            
            result[qtype] = {
                'count': len(qlist),
                'avg_time': np.mean(times),
                'cache_hit_rate': cache_hits / len(qlist) if qlist else 0
            }
            
        return result
        
    def _analyze_system(self, system_metrics: List[SystemMetrics]) -> Dict[str, Any]:
        """分析系统性能"""
        if not system_metrics:
            return {'avg_memory': 0, 'avg_cpu': 0, 'avg_gpu': 0}
            
        memory = [m.memory_usage for m in system_metrics]
        cpu = [m.cpu_usage for m in system_metrics]
        gpu = [m.gpu_usage for m in system_metrics if m.gpu_usage > 0]
        
        result = {
            'avg_memory': np.mean(memory),
            'max_memory': np.max(memory),
            'avg_cpu': np.mean(cpu),
            'max_cpu': np.max(cpu),
        }
        
        if gpu:
            result['avg_gpu'] = np.mean(gpu)
            result['max_gpu'] = np.max(gpu)
            
        return result
        
    def _analyze_cache(self, cache_metrics: List[CacheMetrics]) -> Dict[str, Any]:
        """分析缓存性能"""
        if not cache_metrics:
            return {'avg_hit_rate': 0, 'avg_size': 0}
            
        hit_rates = [m.hit_rate for m in cache_metrics]
        sizes = [m.size for m in cache_metrics]
        
        return {
            'avg_hit_rate': np.mean(hit_rates),
            'max_hit_rate': np.max(hit_rates),
            'min_hit_rate': np.min(hit_rates),
            'avg_size': np.mean(sizes),
            'max_size': np.max(sizes)
        }
        
    def _generate_recommendations(self, metrics: Dict[str, Any]) -> List[str]:
        """生成性能优化建议"""
        recommendations = []
        
        # 查询性能建议
        query_analysis = metrics.get('queries', [])
        if query_analysis:
            avg_time = np.mean([q.processing_time for q in query_analysis])
            if avg_time > 1.0:  # 如果平均查询时间超过1秒
                recommendations.append("查询性能较低，建议优化索引结构")
                
            cache_hit_rate = sum(1 for q in query_analysis if q.cache_hit) / len(query_analysis)
            if cache_hit_rate < 0.6:  # 如果缓存命中率低于60%
                recommendations.append("缓存命中率较低，建议增加缓存大小或优化缓存策略")
        
        # 系统资源建议
        system_analysis = metrics.get('system', [])
        if system_analysis:
            avg_memory = np.mean([m.memory_usage for m in system_analysis])
            if avg_memory > 80:  # 如果内存使用率超过80%
                recommendations.append("内存使用率较高，建议优化内存使用或增加内存")
                
            avg_cpu = np.mean([m.cpu_usage for m in system_analysis])
            if avg_cpu > 70:  # 如果CPU使用率超过70%
                recommendations.append("CPU使用率较高，建议优化计算密集型操作")
        
        return recommendations