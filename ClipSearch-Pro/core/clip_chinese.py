# core/clip_chinese.py
#!/usr/bin/env python3
"""
ClipSearch-Pro CLI
离线图文混合检索：Chinese-CLIP
"""
import argparse
import hashlib
import logging
import sqlite3
import atexit
import sys
import time
from pathlib import Path
from PIL import Image
import torch
import faiss
import numpy as np
from tqdm import tqdm
import pandas as pd
from .query_processor import QueryProcessor
from .monitoring.collector import MetricsCollector
from .monitoring.models import QueryMetrics

# 创建全局查询处理器实例
query_processor = QueryProcessor()

# 创建全局监控收集器实例
metrics_collector = MetricsCollector()

import logging
logger = logging.getLogger(__name__)

# 确保 unified_cache 是全局实例，不会被重新创建
try:
    from .unified_cache import unified_cache
    logger.info(f"导入缓存实例: {id(unified_cache)}")
except ImportError:
    from unified_cache import unified_cache
    logger.info(f"导入缓存实例: {id(unified_cache)}")


# 导入配置和模块
from config.system_config import cfg
try:
    # 相对导入 (当作为模块运行时)
    from .query_enhancer import QueryEnhancer
    from .unified_cache import unified_cache  # 只导入 unified_cache
    from .metrics import perf_timer, record_topk_hit, mem_mb
    from .batch_processor import BatchProcessor
    from .fusion_optimized import fuse_vectors_optimized
    from .multi_strategy import fuse_with_multi_strategy
    from .rerank import init_reranker, rerank
    from .index_manager import index_manager
except ImportError:
    # 绝对导入 (当直接运行时)
    from query_enhancer import QueryEnhancer
    from unified_cache import unified_cache  # 只导入 unified_cache
    from metrics import perf_timer, record_topk_hit, mem_mb
    from batch_processor import BatchProcessor
    from fusion_optimized import fuse_vectors_optimized
    from multi_strategy import fuse_with_multi_strategy
    from rerank import init_reranker, rerank
    from index_manager import index_manager

# 模型缓存
_model_cache = None
_preprocess_cache = None
_tokenize_cache = None

def load_chinese_clip_cached():
    """带缓存的模型加载"""
    global _model_cache, _preprocess_cache, _tokenize_cache
    
    if _model_cache is None:
        try:
            from cn_clip.clip import load_from_name, tokenize
            model, preprocess = load_from_name("ViT-H-14", device=cfg.device, download_root=str(cfg.model_path))
            model.eval()
            
            # 初始化重排序器
            init_reranker(model, preprocess, tokenize, cfg.device)
            
            _model_cache = model
            _preprocess_cache = preprocess
            _tokenize_cache = tokenize
            
            logger.info("Chinese-CLIP模型加载成功并缓存")
        except Exception as e:
            logger.error(f"加载Chinese-CLIP模型失败: {e}")
            raise
    
    return _model_cache, _preprocess_cache, _tokenize_cache

def load_chinese_clip():
    """兼容性函数"""
    return load_chinese_clip_cached()

# ----------------------------- 日志
# 确保日志目录存在
cfg.log_dir.mkdir(exist_ok=True)

#配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(cfg.log_dir / "clipsearch.log", encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
# 创建logger实例
logger = logging.getLogger(__name__)

# ----------------------------- 文件依赖设置
def setup_file_dependencies():
    """设置文件依赖关系，用于智能缓存失效"""
    # # 确保缓存目录存在
    # cfg.cache_dir.mkdir(exist_ok=True, parents=True)
    
    # # 监视数据目录的变化
    # cache_invalidator.setup_file_watcher(cfg.data_dir)
    
    # # 注册模型文件的依赖关系
    # model_files = [
    #     cfg.model_path / "pytorch_model.bin",
    #     cfg.model_path / "config.json",
    #     # 添加其他模型相关文件
    # ]
    
    # for model_file in model_files:
    #     if model_file.exists():
    #         cache_keys = {f"model:{model_file.name}"}
    #         cache_invalidator.register_file_dependency(model_file, cache_keys)
    #         logger.info(f"注册文件依赖: {model_file.name}")
    pass

# ----------------------------- 编码函数
# core/clip_chinese.py
@perf_timer
def encode_image_safe(model, preprocess, path):
    try:
        # 检查缓存 - 使用新的缓存系统
        cached = unified_cache.get("image", path)
        if cached is not None:
            logger.info(f"图片缓存命中: {path}")
            return cached
            
        logger.info(f"开始编码图片: {path}")
        img = Image.open(path).convert("RGB")
        logger.info(f"图片加载成功: {path}")
        
        img_tensor = preprocess(img).unsqueeze(0).to(cfg.device)
        logger.info(f"图片预处理成功: {path}")
        
        with torch.no_grad():
            image_features = model.encode_image(img_tensor)
            logger.info(f"图片编码成功: {path}")
            
            image_features = image_features / image_features.norm(dim=1, keepdim=True)
            logger.info(f"特征归一化成功: {path}")
            
        vec = image_features.squeeze(0).cpu().numpy().astype("float32")
        logger.info(f"转换为numpy数组成功: {path}")
        
        # 保存到缓存
        unified_cache.set("image", path, vec)
        logger.info(f"图片已缓存: {path}")

        return vec
    except Exception as e:
        logger.error(f"编码图片失败 {path}: {e}", exc_info=True)
        return None

@perf_timer
def encode_text_safe(model, tokenize, text):
    try:
        if not text or not text.strip():
            return None
            
        # 检查缓存 - 使用正确的参数
        cached = unified_cache.get("text", text)  # 第一个参数是 content_type，第二个是 content
        if cached is not None:
            logger.info(f"文本缓存命中: {text[:50]}...")
            return cached
        else:
            logger.info(f"文本缓存未命中: {text[:50]}...")
            
        text_tensor = tokenize([text]).to(cfg.device)
        with torch.no_grad():
            text_features = model.encode_text(text_tensor)
            text_features = text_features / text_features.norm(dim=1, keepdim=True)
        vec = text_features.squeeze(0).cpu().numpy().astype("float32")
        
        # 保存到缓存 - 使用正确的参数
        unified_cache.set("text", text, vec)  # 第一个参数是 content_type，第二个是 content，第三个是 value
        logger.info(f"文本已缓存: {text[:50]}...")
        return vec
    except Exception as e:
        logger.warning(f"跳过文本 '{text[:50]}...': {e}")
        return None

# ----------------------------- 文本增强
query_enhancer = QueryEnhancer()

# ----------------------------- 数据库 / FAISS
def init_db_and_index():
    cfg.db_path.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(cfg.db_path)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS image_meta (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        sha256 TEXT,
        path TEXT,
        mtime REAL,
        vector BLOB,
        UNIQUE(path, sha256)
        );
    """)
    conn.commit()
    
    # 使用全局的 index_manager 而不是创建新的索引
    # 确保 index_manager 已初始化
    if not cfg.index_path.exists():
        index_manager.create_new_index()
        logger.info("创建了新索引")
    else:
        logger.info("使用现有索引")
    
    return conn

def flush_batch(conn, rows, vecs):
    if not rows:
        return
    cur = conn.cursor()
    try:
        conn.execute("BEGIN;")
        ids = []
        for sha, path, mtime, vec_bytes in rows:
            cur.execute(
                "INSERT OR IGNORE INTO image_meta(sha256, path, mtime, vector) VALUES (?,?,?,?)",
                (sha, path, mtime, vec_bytes)
            )
            if cur.lastrowid:
                ids.append(cur.lastrowid)
        conn.commit()
        if ids:
            # 使用索引管理器添加向量
            index_manager.add_vectors(vecs, ids)
            logger.info(f"写入批次 {len(ids)} 条，索引已更新")
    except Exception as e:
        conn.rollback()
        logger.error(f"批次写入失败，已回滚：{e}", exc_info=True)
        raise

# ----------------------------- 扫描
def scan(folder: str, csv_file: str, force: bool = False) -> None:
    folder, csv_file = Path(folder), Path(csv_file)
    if not folder.exists() or not csv_file.exists():
        logger.error("路径不存在")
        return
    try:
        model, preprocess, tokenize = load_chinese_clip()
        conn = init_db_and_index()
        
        # 创建批量处理器
        batch_processor = BatchProcessor(model, preprocess, tokenize, cfg.device)
        
        # 读取CSV文件
        df = pd.read_csv(csv_file, encoding="utf-8")
        logger.info(f"CSV文件包含 {len(df)} 行数据")
        effective = len(df)
        cfg.nlist = max(1, min(cfg.nlist, effective // 40))
        logger.info(f"自适应 nlist 调整为 {cfg.nlist}")

        # 收集所有需要处理的数据
        all_image_paths = []
        all_texts = []
        for img_path, text in zip(df["Target:FILE"], df["Text"]):
            img_full = folder / Path(img_path)
            if img_full.exists():
                all_image_paths.append(img_full)
                all_texts.append(text)
        
        # 批量编码
        logger.info("开始批量编码...")
        image_vectors = batch_processor.encode_images_batch(all_image_paths)
        text_vectors = batch_processor.encode_texts_batch(all_texts)
        
        # 处理编码结果
        training_vectors = []
        img_fail = txt_fail = succ = 0
        
        for img_vec, txt_vec, img_path in zip(image_vectors, text_vectors, all_image_paths):
            if img_vec is None:
                img_fail += 1
                continue
            if txt_vec is None:
                txt_fail += 1
                continue
                
            # 使用融合方法
            combined = fuse_vectors_optimized(txt_vec, img_vec, 0.5, 0.5, "weighted")
            training_vectors.append(combined)
            succ += 1
            
            if len(training_vectors) >= cfg.nlist * 40:
                break
                
        logger.info(f"统计: 成功 {succ}, 图片失败 {img_fail}, 文本失败 {txt_fail}")

        if len(training_vectors) < cfg.nlist:
            logger.error("训练数据不足，无法训练索引")
            conn.close()
            return

        logger.info("开始训练索引...")
        train_np = np.vstack(training_vectors).astype('float32')

        # 确保训练样本数量足够
        if len(training_vectors) < cfg.nlist:
            logger.warning(f"训练样本数量({len(training_vectors)})小于聚类中心数({cfg.nlist})，无法训练索引")
            conn.close()
            return

        # 使用 index_manager 训练索引
        if hasattr(index_manager, 'train_index_with_vectors'):
            index_manager.train_index_with_vectors(train_np)
        else:
            # 回退到直接训练
            index_manager.index.train(train_np)
        logger.info("索引训练完成")

        # 处理所有数据
        rows, vecs = [], []
        for img_vec, txt_vec, img_path, text in zip(image_vectors, text_vectors, all_image_paths, all_texts):
            if img_vec is None or txt_vec is None:
                continue
                
            # 使用融合方法
            combined = fuse_vectors_optimized(txt_vec, img_vec, 0.5, 0.5, "weighted")
            sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
            rows.append((sha, str(img_path.resolve()), img_path.stat().st_mtime, combined.tobytes()))
            vecs.append(combined)
            
            if len(rows) >= cfg.batch:
                flush_batch(conn, rows, vecs)
                rows.clear(); vecs.clear()
                
        if rows:
            flush_batch(conn, rows, vecs)

        conn.close()
        logger.info("索引已写入 %s", cfg.index_path)

    except Exception as e:
        logger.error(f"扫描过程中出现错误: {e}", exc_info=True)
        if 'conn' in locals():
            conn.close()

# ----------------------------- 检索
def _search_core(vec: np.ndarray, topk: int):
    if vec is None:
        return []
    
    # 使用索引管理器进行搜索
    scores, idxs = index_manager.search(vec, topk)
    
    conn = sqlite3.connect(cfg.db_path)
    cur = conn.cursor()
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        cur.execute("SELECT path FROM image_meta WHERE id=?", (int(idx),))
        row = cur.fetchone()
        if row:
            results.append((float(score), row[0]))
    conn.close()
    return results

@perf_timer
def search_text(query: str, topk: int = cfg.topk_default):
    model, _, tokenize = load_chinese_clip()
    expanded = query_enhancer.expand_query(query)
    vec = encode_text_safe(model, tokenize, expanded)
    results = _search_core(vec, topk)
    record_topk_hit(query, topk, len(results))
    for s, p in results:
        print(s, p)

@perf_timer
def search_image(image_path: str, topk: int = cfg.topk_default):
    model, preprocess, _ = load_chinese_clip()
    vec = encode_image_safe(model, preprocess, Path(image_path))
    results = _search_core(vec, topk)
    record_topk_hit(image_path, topk, len(results))
    for s, p in results:
        print(s, p)

@perf_timer
@perf_timer
def search_mix(query: str, image_path: str, w_text: float, w_img: float,
               topk: int = cfg.topk_default, rerank_flag: bool = False, 
               fusion_method: str = cfg.default_fusion_method):
    """混合搜索函数 - 使用查询处理器优化"""
    print(f"DEBUG: 原始参数 - query: {query}, image: {image_path}, "
          f"w_text: {w_text}, w_img: {w_img}, fusion_method: {fusion_method}")
    start_time = time.time()
    
    # 使用查询处理器分析和优化查询
    processed_query = query_processor.process_query(query, image_path)
    print(f"DEBUG: 查询分析结果 - {processed_query}")
    
    # 使用优化后的参数
    optimized_params = processed_query['params']
    model, preprocess, tokenize = load_chinese_clip()

    txt_vec = img_vec = None
    if query:
        # 使用扩展后的查询
        expanded_query = processed_query['analysis'].expanded_query
        txt_vec = encode_text_safe(model, tokenize, expanded_query)
    if image_path:
        img_vec = encode_image_safe(model, preprocess, Path(image_path))

    if txt_vec is None and img_vec is None:
        return []
    
    # 使用优化后的融合方法和权重
    vec = fuse_with_multi_strategy(
        txt_vec, img_vec, 
        optimized_params['text_weight'], 
        optimized_params['image_weight'], 
        processed_query['fusion_method'], 
        query, image_path
    )
    
    print(f"DEBUG: 优化后参数 - text_weight: {optimized_params['text_weight']}, "
          f"image_weight: {optimized_params['image_weight']}, "
          f"fusion_method: {processed_query['fusion_method']}")
    
    results = _search_core(vec, optimized_params['top_k'] * (3 if optimized_params['rerank'] else 1))

    if optimized_params['rerank'] and results:
        paths = [Path(p) for _, p in results]
        results = rerank(query, paths, optimized_params['top_k'])

    # 记录Top-K命中
    search_key = f"{query}_{image_path}" if query and image_path else query or image_path
    record_topk_hit(search_key, optimized_params['top_k'], len(results))
    
    for s, p in results:
        print(f"{s} {p}")
        
    # 记录查询性能指标
    processing_time = time.time() - start_time
    query_metrics = QueryMetrics(
        query_id=f"{hash(query)}_{hash(image_path)}",
        query_type="mixed",
        processing_time=processing_time,
        cache_hit=False,  # 需要根据实际情况设置
        result_count=len(results)
    )
    
    metrics_collector.record_query(query_metrics)
    
    return results

# ----------------------------- 性能报告
def generate_perf_report(save_to_file=False):
    from .metrics import get_performance_stats, save_performance_report
    
    stats = get_performance_stats()
    
    print("=== 性能报告 ===")
    print(f"生成时间: {stats['timestamp']}")
    print()
    
    print("编码时间统计 (秒):")
    encode = stats['encode_time']
    print(f"  次数: {encode['count']}, 平均: {encode['mean']:.4f}, 最大: {encode['max']:.4f}, 最小: {encode['min']:.4f}")
    
    print("搜索时间统计 (秒):")
    search = stats['search_time']
    print(f"  次数: {search['count']}, 平均: {search['mean']:.4f}, 最大: {search['max']:.4f}, 最小: {search['min']:.4f}")
    
    print("内存使用统计 (MB):")
    memory = stats['memory_usage']
    print(f"  次数: {memory['count']}, 平均: {memory['mean']:.2f}, 最大: {memory['max']:.2f}, 最小: {memory['min']:.2f}")
    
    print("缓存效率:")
    cache = stats['cache_efficiency']
    print(f"  命中: {cache['hits']}, 未命中: {cache['misses']}, 命中率: {cache['ratio']:.2%}")
    
    print("Top-K 效率:")
    for topk, efficiency in stats['topk_efficiency'].items():
        print(f"  Top-{topk}: 平均命中 {efficiency['avg_hits']:.1f}, 最大: {efficiency['max_hits']}, 最小: {efficiency['min_hits']}")
    
    if save_to_file:
        report_path = save_performance_report()
        print(f"\n性能报告已保存到: {report_path}")
    
    return stats

# ----------------------------- 缓存统计
def show_cache_stats(clear=False):
    """显示缓存统计信息"""
    if clear:
        unified_cache.clear()
        print("缓存已清空")
        return
    
    stats = unified_cache.stats()
    
    print("=== 缓存统计 ===")
    print(f"总项目数: {stats['total_items']}")
    print(f"图片缓存: {stats['image_items']}")
    print(f"文本缓存: {stats['text_items']}")
    print(f"修改时间记录: {stats['mtime_entries']}")
    
    # 检查是否有命中率信息
    if 'hits' in stats and 'misses' in stats:
        total_requests = stats['hits'] + stats['misses']
        hit_rate = stats['hits'] / total_requests if total_requests > 0 else 0
        print(f"命中次数: {stats['hits']}")
        print(f"未命中次数: {stats['misses']}")
        print(f"总请求数: {total_requests}")
        print(f"命中率: {hit_rate:.2%}")
    else:
        print("命中统计信息不可用")
    
    return stats

# ----------------------------- 添加清空性能数据函数
def clear_performance_data_cmd(confirm=False):
    from .metrics import clear_performance_data
    if confirm:
        clear_performance_data()
    else:
        print("请使用 --confirm 参数来确认清空性能数据")

# ----------------------------- 注册退出处理函数
@atexit.register
def save_cache_on_exit():
    """退出时保存缓存和清理资源"""
    try:
        # 保存缓存
        if hasattr(unified_cache, 'save'):
            unified_cache.save()
        # else:
        #     # 回退到简单保存
        #     unified_cache.disk_cache._check_and_cleanup()
        
        # # 停止监控
        # if hasattr(cache_monitor, 'stop_monitoring'):
        #     cache_monitor.stop_monitoring()
            
        # # 停止文件监视器
        # if hasattr(cache_invalidator, 'stop_file_watcher'):
        #     cache_invalidator.stop_file_watcher()
            
        print("缓存已保存，监控已停止")
    except Exception as e:
        print(f"退出处理错误: {e}")

# ----------------------------- CLI
def main():
    """主函数，用于命令行接口"""
    # 设置文件依赖
    setup_file_dependencies()
    # 启动监控
    metrics_collector.start_collection()
    
    parser = argparse.ArgumentParser(description="ClipSearch-Pro CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("scan")
    p1.add_argument("--folder", default="data/images", help="图片目录")
    p1.add_argument("--csv_file", default="data/custom-library/clean_1000_long.csv", help="CSV 文件路径")
    p1.add_argument("--force", action="store_true", help="强制全量重建")

    p2 = sub.add_parser("search")
    p2.add_argument("query", help="文本查询")
    p2.add_argument("--topk", type=int, default=cfg.topk_default, help="返回条数")

    p3 = sub.add_parser("search_img")
    p3.add_argument("image", help="图片路径")
    p3.add_argument("--topk", type=int, default=cfg.topk_default, help="返回条数")

    p4 = sub.add_parser("search_mix")
    p4.add_argument("--query", help="文本查询")
    p4.add_argument("--image", help="图片路径")
    p4.add_argument("--w_text", type=float, default=cfg.default_text_weight, help="文本权重")
    p4.add_argument("--w_img", type=float, default=cfg.default_image_weight, help="图片权重")
    p4.add_argument("--topk", type=int, default=cfg.topk_default, help="返回条数")
    p4.add_argument("--rerank", action="store_true", help="启用 Chinese-CLIP rerank")
    p4.add_argument("--fusion_method", type=str, default=cfg.default_fusion_method, 
                    choices=cfg.fusion_methods,
                    help="向量融合方法")

    p5 = sub.add_parser("perf_report")
    p5.add_argument("--save", action="store_true", help="保存性能报告到文件")

    p6 = sub.add_parser("cache_stats")
    p6.add_argument("--clear", action="store_true", help="清空缓存")

    p7 = sub.add_parser("clear_perf_data")
    p7.add_argument("--confirm", action="store_true", help="确认清空性能数据")

    args = parser.parse_args()
    try:
        if args.cmd == "scan":
            scan(args.folder, args.csv_file, force=args.force)
        elif args.cmd == "search":
            search_text(args.query, args.topk)
        elif args.cmd == "search_img":
            search_image(args.image, args.topk)
        elif args.cmd == "search_mix":
            search_mix(args.query, args.image, args.w_text, args.w_img, args.topk, args.rerank, args.fusion_method)
        elif args.cmd == "perf_report":
            generate_perf_report(args.save)
        elif args.cmd == "cache_stats":
            show_cache_stats(args.clear)
        elif args.cmd == "clear_perf_data":
            clear_performance_data_cmd(args.confirm)
    except Exception as e:
        logger.error("命令执行失败: %s", e, exc_info=True)

# 修改文件末尾的代码，将原来的 argparse 代码替换为调用 main()
if __name__ == "__main__":
    main()