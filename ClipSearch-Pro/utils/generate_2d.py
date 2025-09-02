"""
generate_2d.py - 修复版
支持多种投影方法和更好的性能
"""
import json, sqlite3, numpy as np
from pathlib import Path
import logging
from sklearn.manifold import TSNE
import sklearn

# 添加项目根目录到Python路径
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.system_config import cfg

logger = logging.getLogger(__name__)
OUT_FILE = Path("cache/points_2d.json")

def main():
    """主函数 - 增强版，支持多种投影方法"""
    conn = sqlite3.connect(cfg.db_path)
    cur = conn.cursor()
    rows = cur.execute("SELECT id, vector FROM image_meta").fetchall()
    
    if not rows:
        print("无数据")
        return

    ids, vecs = [], []
    for rid, blob in rows:
        vec = np.frombuffer(blob, dtype=np.float32)
        if vec.size == cfg.dim:
            ids.append(rid)
            vecs.append(vec)
    
    if not vecs:
        print("没有找到有效向量")
        return
        
    vecs = np.vstack(vecs).astype(np.float32)

    # 根据配置选择投影方法
    if cfg.projection_method.lower() == "umap":
        points_2d = project_with_umap(vecs)
    else:
        points_2d = project_with_tsne(vecs)

    # 写入 JSON - 优化格式
    data = {str(id_val): [float(x), float(y)] for id_val, (x, y) in zip(ids, points_2d)}
    
    OUT_FILE.parent.mkdir(exist_ok=True)
    OUT_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    print(f"生成 {len(data)} 个2D坐标 → {OUT_FILE}，使用 {cfg.projection_method.upper()} 方法")

def project_with_tsne(vectors):
    """使用t-SNE进行投影"""
    perplexity = min(30, len(vectors) - 1) if len(vectors) > 30 else max(5, len(vectors) - 1)
    
    # 检查scikit-learn版本并选择正确的参数名
    sklearn_version = sklearn.__version__
    
    # 对于不同版本的scikit-learn使用不同的参数名
    if sklearn_version >= '0.23.0':
        # 新版本使用max_iter
        tsne = TSNE(
            n_components=2, 
            random_state=42, 
            perplexity=perplexity,
            max_iter=1000,  # 新版本参数名
            learning_rate=200
        )
    else:
        # 旧版本使用n_iter
        tsne = TSNE(
            n_components=2, 
            random_state=42, 
            perplexity=perplexity,
            n_iter=1000,    # 旧版本参数名
            learning_rate=200
        )
    
    return tsne.fit_transform(vectors)

def project_with_umap(vectors):
    """使用UMAP进行投影（如果可用）"""
    try:
        import umap
        reducer = umap.UMAP(
            n_components=2,
            random_state=42,
            n_neighbors=min(15, len(vectors) - 1),
            min_dist=0.1
        )
        return reducer.fit_transform(vectors)
    except ImportError:
        logger.warning("UMAP不可用，回退到t-SNE")
        return project_with_tsne(vectors)

if __name__ == "__main__":
    main()