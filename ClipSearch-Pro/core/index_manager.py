# core/index_manager.py
import faiss
import numpy as np
import logging
import sqlite3
import time
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
import threading

from config.system_config import cfg

logger = logging.getLogger(__name__)

class IndexManager:
    def __init__(self):
        self.index = None
        self.training_vectors = []
        self.last_training_time = 0
        self.vectors_since_training = 0
        self.optimization_in_progress = False
        self.temp_index_path = cfg.index_path.parent / "faiss_ivf_temp.index"
        
        self.load_or_create_index()
        self._start_background_optimizer()
    
    def _start_background_optimizer(self):
        """启动后台优化线程"""
        def optimization_worker():
            while True:
                try:
                    time.sleep(300)  # 每5分钟检查一次
                    if self._should_optimize():
                        self._perform_background_optimization()
                except Exception as e:
                    logger.error(f"后台优化错误: {e}")
                    time.sleep(60)  # 出错后等待1分钟
        
        thread = threading.Thread(target=optimization_worker, daemon=True)
        thread.start()
        logger.info("后台索引优化线程已启动")
    
    def _should_optimize(self) -> bool:
        """判断是否需要优化"""
        # 基于各种条件判断是否需要优化
        if not self.index or not hasattr(self.index, 'ntotal'):
            return False
        
        # 如果向量数量增加了一定比例，建议优化
        if self.vectors_since_training > max(1000, self.index.ntotal * 0.1):
            return True
            
        # 如果距离上次训练已经很久，建议优化
        if time.time() - self.last_training_time > 24 * 3600:  # 24小时
            return True
            
        return False
    
    def _perform_background_optimization(self):
        """执行后台优化"""
        if self.optimization_in_progress:
            return
            
        self.optimization_in_progress = True
        try:
            logger.info("开始后台索引优化")
            
            # 这里可以添加各种优化策略
            # 例如：重新训练、压缩、调整参数等
            
            # 简单示例：调整nprobe参数
            if hasattr(self.index, 'nprobe'):
                current_nprobe = self.index.nprobe
                optimal_nprobe = self._calculate_optimal_nprobe()
                if optimal_nprobe != current_nprobe:
                    self.index.nprobe = optimal_nprobe
                    logger.info(f"调整nprobe从 {current_nprobe} 到 {optimal_nprobe}")
            
            # 重置计数器
            self.vectors_since_training = 0
            self.last_training_time = time.time()
            
            logger.info("后台索引优化完成")
        except Exception as e:
            logger.error(f"后台优化失败: {e}")
        finally:
            self.optimization_in_progress = False
    
    def _calculate_optimal_nprobe(self) -> int:
        """计算最优的nprobe参数"""
        # 基于数据量和查询负载的简单启发式算法
        if not hasattr(self.index, 'ntotal') or self.index.ntotal == 0:
            return cfg.nprobe
            
        if self.index.ntotal < 10000:
            return min(8, cfg.nprobe)
        elif self.index.ntotal < 50000:
            return min(16, cfg.nprobe)
        else:
            return min(32, cfg.nprobe)
    
    def load_or_create_index(self):
        """加载或创建索引"""
        if cfg.index_path.exists():
            try:
                self.index = faiss.read_index(str(cfg.index_path))
                logger.info(f"已加载现有索引: {cfg.index_path}")
                
                # 如果是IVF索引，设置nprobe
                if hasattr(self.index, 'nprobe'):
                    self.index.nprobe = cfg.nprobe
                    
            except Exception as e:
                logger.error(f"加载索引失败: {e}")
                self.create_new_index()
        else:
            self.create_new_index()
    
    def create_new_index(self):
        """创建新索引"""
        cfg.index_path.parent.mkdir(exist_ok=True, parents=True)
        
        # # 获取向量数量估计
        # num_vectors = self._estimate_vector_count()

        # # 智能选择索引类型
        # index_type = self._select_optimal_index_type(num_vectors)

        if cfg.index_type == "IVFPQ":
            quantizer = faiss.IndexFlatIP(cfg.dim)
            self.index = faiss.IndexIVFPQ(
                quantizer, cfg.dim, cfg.nlist, cfg.pq_m, cfg.pq_nbits
            )
            self.index.nprobe = cfg.nprobe
            logger.info(f"创建IVFPQ索引: nlist={cfg.nlist}, pq_m={cfg.pq_m}, nbits={cfg.pq_nbits}")
            
        elif cfg.index_type == "IVFFlat":
            quantizer = faiss.IndexFlatIP(cfg.dim)
            self.index = faiss.IndexIVFFlat(quantizer, cfg.dim, cfg.nlist, faiss.METRIC_INNER_PRODUCT)
            self.index.nprobe = cfg.nprobe
            logger.info(f"创建IVFFlat索引: nlist={cfg.nlist}")
            
        else:
            self.index = faiss.IndexFlatIP(cfg.dim)
            logger.info("创建Flat索引")
    
    def add_vectors(self, vectors: List[np.ndarray], ids: Optional[List[int]] = None):
        """添加向量到索引"""
        if not vectors:
            return
        
        vectors_np = np.vstack(vectors).astype("float32")
        
        # 如果需要训练且索引尚未训练
        if cfg.incremental_training and hasattr(self.index, 'is_trained') and not self.index.is_trained:
            self.training_vectors.extend(vectors)
            
            # 检查是否有足够的训练样本
            if len(self.training_vectors) >= cfg.min_training_samples:
                self.train_index()
        
        # 添加向量到索引
        if ids is not None:
            ids_np = np.array(ids, dtype=np.int64)
            self.index.add_with_ids(vectors_np, ids_np)
        else:
            self.index.add(vectors_np)
        
        # 更新训练计数器
        self.vectors_since_training += len(vectors)
        
        # 定期重新训练索引
        if (cfg.incremental_training and 
            self.vectors_since_training >= cfg.training_interval and
            hasattr(self.index, 'is_trained') and self.index.is_trained and
            self.vectors_since_training >= cfg.nlist):
            self.retrain_index()
        
        # 保存索引
        self.save_index()
    
    def train_index(self):
        """训练索引"""
        if not self.training_vectors:
            logger.warning("没有训练数据")
            return
        
        logger.info(f"开始训练索引，使用 {len(self.training_vectors)} 个样本")
        train_vectors = np.vstack(self.training_vectors).astype("float32")
        
        try:
            self.index.train(train_vectors)
            logger.info("索引训练完成")
            self.training_vectors = []
            self.last_training_time = time.time()
        except Exception as e:
            logger.error(f"索引训练失败: {e}")
    
    def retrain_index(self):
        """重新训练索引以适应数据分布变化"""
        logger.info("开始重新训练索引")
        
        # 从数据库中获取所有向量用于训练
        conn = sqlite3.connect(cfg.db_path)
        cur = conn.cursor()
        cur.execute("SELECT vector FROM image_meta")
        all_vectors = []
        
        for row in cur.fetchall():
            vec = np.frombuffer(row[0], dtype=np.float32)
            all_vectors.append(vec)
        
        conn.close()
        
        if not all_vectors:
            logger.warning("没有数据用于重新训练")
            return
        
        # 确保训练样本数量足够
        if len(all_vectors) < cfg.nlist:
            logger.warning(f"训练样本数量({len(all_vectors)})小于聚类中心数({cfg.nlist})，跳过重新训练")
            return
        
        # 创建临时索引
        if cfg.index_type == "IVFPQ":
            quantizer = faiss.IndexFlatIP(cfg.dim)
            new_index = faiss.IndexIVFPQ(
                quantizer, cfg.dim, cfg.nlist, cfg.pq_m, cfg.pq_nbits
            )
        else:
            quantizer = faiss.IndexFlatIP(cfg.dim)
            new_index = faiss.IndexIVFFlat(quantizer, cfg.dim, cfg.nlist, faiss.METRIC_INNER_PRODUCT)
        
        # 训练新索引
        train_vectors = np.vstack(all_vectors).astype("float32")
        new_index.train(train_vectors)
        
        # 添加所有向量到新索引
        ids = list(range(1, len(all_vectors) + 1))
        new_index.add_with_ids(train_vectors, np.array(ids, dtype=np.int64))
        
        # 替换旧索引
        self.index = new_index
        self.vectors_since_training = 0
        self.last_training_time = time.time()
        
        # 保存新索引
        faiss.write_index(self.index, str(self.temp_index_path))
        self.temp_index_path.replace(cfg.index_path)
        
        logger.info("索引重新训练完成")
    
    def train_index_with_vectors(self, vectors: np.ndarray):
        """使用指定的向量训练索引"""
        if not self.index.is_trained:
            logger.info(f"开始训练索引，使用 {len(vectors)} 个样本")
        try:
            self.index.train(vectors)
            logger.info("索引训练完成")
            self.last_training_time = time.time()
        except Exception as e:
            logger.error(f"索引训练失败: {e}")
    
    def save_index(self):
        """保存索引到文件"""
        try:
            faiss.write_index(self.index, str(self.temp_index_path))
            self.temp_index_path.replace(cfg.index_path)
            logger.debug("索引已保存")
        except Exception as e:
            logger.error(f"保存索引失败: {e}")
    
    def search(self, query_vector: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """搜索相似向量"""
        if self.index is None:
            raise ValueError("索引未初始化")
        
        # 确保查询向量格式正确
        if len(query_vector.shape) == 1:
            query_vector = query_vector.reshape(1, -1)
        
        query_vector = query_vector.astype("float32")
        
        # 执行搜索
        distances, indices = self.index.search(query_vector, k)
        return distances, indices
    
    def remove_vectors(self, ids: List[int]):
        """从索引中移除向量"""
        if hasattr(self.index, 'remove_ids'):
            id_array = np.array(ids, dtype=np.int64)
            self.index.remove_ids(id_array)
            self.save_index()
            logger.info(f"已从索引中移除 {len(ids)} 个向量")
        else:
            logger.warning("当前索引类型不支持移除操作")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取索引统计信息"""
        if not self.index:
            return {}
        
        stats = {
            "total_vectors": self.index.ntotal if hasattr(self.index, 'ntotal') else 0,
            "dimension": self.index.d if hasattr(self.index, 'd') else 0,
            "is_trained": self.index.is_trained if hasattr(self.index, 'is_trained') else True,
            "index_type": type(self.index).__name__,
            "vectors_since_training": self.vectors_since_training,
            "last_training_time": self.last_training_time,
            "optimization_in_progress": self.optimization_in_progress
        }
        
        # 添加特定于索引类型的详细信息
        if hasattr(self.index, 'nlist'):
            stats["nlist"] = self.index.nlist
        if hasattr(self.index, 'nprobe'):
            stats["nprobe"] = self.index.nprobe
        if hasattr(self.index, 'pq'):
            stats["pq_m"] = self.index.pq.M
            stats["pq_nbits"] = self.index.pq.nbits
            
        return stats

# 全局索引管理器实例
index_manager = IndexManager()