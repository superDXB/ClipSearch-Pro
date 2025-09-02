#!/usr/bin/env python3
"""
umap_anchor.py - Chinese-CLIP 版本
生成 anchors.json（锚点）供增量使用
"""
import json, sqlite3, numpy as np
from pathlib import Path
from sklearn.manifold import TSNE
from config import Cfg

ANCHOR_PATH = Path("cache/anchors.json")
conn = sqlite3.connect(Cfg.db_path)
rows = conn.execute("SELECT id, vector FROM image_meta").fetchall()
if len(rows) < 100:
    print("样本太少，跳过锚点生成"); exit(0)

ids, vecs = [], []
for rid, blob in rows:
    vec = np.frombuffer(blob, dtype=np.float32)
    if vec.size == Cfg.dim:  # 使用配置中的维度
        ids.append(rid)
        vecs.append(vec)

# 随机 10 % 当锚点
N = max(100, int(len(vecs)*0.1))
idx = np.random.choice(len(vecs), N, replace=False)
anchors = np.vstack([vecs[i] for i in idx])
tsne = TSNE(n_components=2, random_state=42)
anchors_2d = tsne.fit_transform(anchors)

json_data = {
    "anchors": anchors_2d.tolist(),
    "ids": [ids[i] for i in idx]
}
ANCHOR_PATH.parent.mkdir(exist_ok=True)
ANCHOR_PATH.write_text(json.dumps(json_data, indent=2))
print(f"生成锚点 {len(anchors_2d)} 个 → {ANCHOR_PATH}")