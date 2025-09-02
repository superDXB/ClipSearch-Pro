#!/usr/bin/env python3
"""
update_2d.py - Chinese-CLIP 版本
被 watcher 增量调用
python update_2d.py --add 123
python update_2d.py --del 123
"""
import json
import argparse
import sqlite3
import numpy as np
from pathlib import Path
from config import Cfg

ANCHOR_PATH = Path("cache/anchors.json")
POINTS_PATH = Path("cache/points_2d.json")

# ---------- 内部工具 ----------
def load_anchors():
    if not ANCHOR_PATH.exists():
        return None, None
    data = json.loads(ANCHOR_PATH.read_text())
    return np.array(data["anchors"], dtype=np.float32), data["ids"]

def load_or_init_points():
    if not POINTS_PATH.exists():
        return {}
    data = json.loads(POINTS_PATH.read_text())
    # 处理新旧格式兼容
    if isinstance(data, list):
        # 旧格式: [{"id": 1, "x": 0.1, "y": 0.2}, ...]
        return {item["id"]: [item["x"], item["y"]] for item in data}
    else:
        # 新格式: {"1": [0.1, 0.2], "2": [0.3, 0.4], ...}
        return {int(k): v for k, v in data.items()}

def save_points(points):
    POINTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    POINTS_PATH.write_text(
        json.dumps({str(k): v for k, v in points.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

def add_id(img_id: int):
    anchors, anchor_ids = load_anchors()
    if anchors is None:
        return
    
    conn = sqlite3.connect(Cfg.db_path)
    row = conn.execute("SELECT vector FROM image_meta WHERE id=?", (img_id,)).fetchone()
    if not row:
        conn.close()
        return
    
    vec = np.frombuffer(row[0], dtype=np.float32)
    if vec.size != Cfg.dim:  # 检查维度是否匹配
        conn.close()
        return
    
    # 找到最近的锚点（使用1024维向量计算距离）
    min_dist = float('inf')
    nearest_point = None
    nearest_index = -1
    
    # 加载所有锚点的原始1024维向量
    anchor_vectors = []
    for anchor_id in anchor_ids:
        a_row = conn.execute("SELECT vector FROM image_meta WHERE id=?", (anchor_id,)).fetchone()
        if a_row:
            anchor_vec = np.frombuffer(a_row[0], dtype=np.float32)
            anchor_vectors.append(anchor_vec)
    
    if not anchor_vectors:
        conn.close()
        return
    
    # 计算与每个锚点的距离
    for i, anchor_vec in enumerate(anchor_vectors):
        dist = np.linalg.norm(anchor_vec - vec)
        if dist < min_dist:
            min_dist = dist
            nearest_index = i
    
    if nearest_index >= 0:
        # 使用锚点的2D坐标作为新点的坐标
        nearest_point = anchors[nearest_index]
        points = load_or_init_points()
        points[img_id] = nearest_point.tolist()
        save_points(points)
    
    conn.close()

def del_id(img_id: int):
    points = load_or_init_points()
    points.pop(img_id, None)
    save_points(points)

# ---------- CLI ----------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="增量 2D 坐标更新")
    parser.add_argument("--add", type=int, help="新增 id")
    parser.add_argument("--del", type=int, help="删除 id")
    args = parser.parse_args()

    if getattr(args, "add", None) is not None:
        add_id(getattr(args, "add", None))
    if getattr(args, "del", None) is not None:
        del_id(getattr(args, "del", None))

    