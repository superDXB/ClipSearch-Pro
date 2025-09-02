# 系统配置 - 确保以下配置正确
# 系统配置 - 优化版本
from dataclasses import dataclass, field
from pathlib import Path
import torch
import os
from typing import List, Dict, Any, Optional

@dataclass
class SystemConfig:
    # 设备配置
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # 向量索引配置 - Chinese-CLIP huge 输出维度是1024
    nlist: int = 16  # 增加聚类中心数量以提高精度
    nprobe: int = 16  # 适度增加以平衡精度和速度
    batch: int = 500
    dim: int = 1024
    
    # 索引类型配置
    index_type: str = "IVFPQ"  # 可选: "IVFFlat", "IVFPQ", "Flat"
    pq_m: int = 16  # PQ 压缩的子空间数量
    pq_nbits: int = 8  # PQ 压缩的比特数
    
    # 增量训练配置
    incremental_training: bool = True
    training_interval: int = 5000  # 每添加1000个向量后重新训练
    min_training_samples: int = 50000  # 最小训练样本数
    
    # 路径配置
    db_path: Path = Path("cache/clip.db")
    index_path: Path = Path("cache/faiss_ivf.index")
    data_dir: Path = Path("data")
    log_dir: Path = Path("logs")
    temp_index_path: Path = Path("cache/faiss_ivf_temp.index")  # 临时索引路径

    # 模型配置
    model_name: str = "chinese-clip-huge"
    model_path: Path = Path("local_models/chinese-clip-huge")

    # 文本增强配置
    enable_query_expansion: bool = True
    expansion_lang: str = "zh"

    # 性能优化
    use_model_cache: bool = True
    cache_maxsize: int = 50000
    
    # 内存优化
    use_pinned_memory: bool = True if torch.cuda.is_available() else False
    max_vectors_in_memory: int = 50000  # 内存中最多保留的向量数量

    # 融合配置
    fusion_methods: List[str] = field(default_factory=lambda: [
        "weighted", "normalized", "max_pooling", "min_pooling", 
        "geometric", "harmonic", "dynamic", "auto"
    ])
    default_fusion_method: str = "auto"
    
    # 融合权重默认值
    default_text_weight: float = 0.5
    default_image_weight: float = 0.5
    
    # 多策略配置
    strategy_mapping: Dict[str, str] = field(default_factory=lambda: {
        "text_only": "normalized",
        "image_only": "normalized", 
        "mixed": "dynamic_improved"
    })
    
    # 性能配置
    batch_size: int = 50
    topk_default: int = 3
    
    # 监控配置
    enable_perf_monitoring: bool = True
    perf_log_interval: int = 100  # 每100次操作记录一次性能

    # 缓存配置
    cache_dir: Path = Path("cache/storage")
    memory_cache_size: int = 10000
    disk_cache_max_size: int = 1000000  # 1GB
    cache_ttl: int = 86400  # 24小时默认TTL
    cache_monitor_interval: int = 300  # 5分钟

    # 投影配置
    projection_algorithm: str = "umap"
    projection_update_interval: int = 3600
    max_anchor_points: int = 1000
    projection_cache_size: int = 10000


    # 仅添加可视化相关的最小配置
    visualization_max_points: int = 5000  # 最大显示点数
    point_size: int = 4                   # 点的大小
    enable_plotly_interaction: bool = True  # 启用Plotly交互
    projection_method: str = "tsne"       # 投影方法: tsne 或 umap

# 实例化配置
cfg = SystemConfig()
