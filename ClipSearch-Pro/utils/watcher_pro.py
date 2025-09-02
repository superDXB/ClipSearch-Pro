#!/usr/bin/env python3
"""
watcher_pro.py - Chinese-CLIP 版本 
零阻塞增量索引：双缓冲 + WAL + 碎片整理 + 2D 增量
python watcher_pro.py data/images
"""
import os
import sqlite3
import hashlib
import time
import threading
import logging
from pathlib import Path
from subprocess import run

import numpy as np
import faiss
import torch
from PIL import Image
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler, FileCreatedEvent, FileModifiedEvent, FileMovedEvent, FileDeletedEvent

import sys

# 使用Chinese-CLIP替代原来的编码器
from cn_clip.clip import load_from_name, tokenize

# ----------------- 配置 -----------------
DB_PATH = Path("cache/clip.db")
INDEX_PATH = Path("cache/faiss_ivf.index")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 设置更详细的日志
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("watcher_debug.log", encoding='utf-8'),
        logging.StreamHandler(stream=sys.stdout)  
    ]
)
logger = logging.getLogger("watcher")

# ----------------- Chinese-CLIP 模型加载 -----------------
try:
    model, preprocess = load_from_name("ViT-H-14", device=DEVICE, download_root='local_models/chinese-clip-huge')
    model.eval()
    logger.info("Chinese-CLIP模型加载成功")
except Exception as e:
    logger.error(f"加载Chinese-CLIP模型失败: {e}")
    raise

# ----------------- 工具函数 -----------------
@torch.no_grad()
def encode_image(path: Path):
    try:
        logger.debug(f"编码图片: {path}")
        img = Image.open(path).convert("RGB")
        img_tensor = preprocess(img).unsqueeze(0).to(DEVICE)
        image_features = model.encode_image(img_tensor)
        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        logger.debug(f"成功编码图片: {path}")
        return image_features.squeeze(0).cpu().numpy().astype("float32")
    except Exception as e:
        logger.warning(f"编码图片失败 {path}: {e}")
        return None

@torch.no_grad()
def encode_text(text=""):
    if not text:
        text = ""
    try:
        logger.debug(f"编码文本: '{text[:50]}...'")
        text_tensor = tokenize([text]).to(DEVICE)
        text_features = model.encode_text(text_tensor)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)
        logger.debug(f"成功编码文本: '{text[:50]}...'")
        return text_features.squeeze(0).cpu().numpy().astype("float32")
    except Exception as e:
        logger.warning(f"编码文本失败 '{text[:50]}...': {e}")
        return None

def combine_vectors(img_vec, txt_vec):
    """结合图像和文本向量（使用平均）"""
    if img_vec is None and txt_vec is None:
        return None
    if img_vec is None:
        return txt_vec
    if txt_vec is None:
        return img_vec
    return (img_vec + txt_vec) / 2

# ----------------- 数据库 -----------------
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
conn.execute("PRAGMA journal_mode=WAL;")
conn.execute("PRAGMA synchronous=NORMAL;")
conn.execute("""
CREATE TABLE IF NOT EXISTS image_meta (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sha256 TEXT,
    path TEXT UNIQUE,
    mtime REAL,
    vector BLOB
);
""")

# ----------------- 索引双缓冲 -----------------
index_rw = None
index_ro = None
if INDEX_PATH.exists():
    logger.info(f"加载现有索引: {INDEX_PATH}")
    index_rw = faiss.read_index(str(INDEX_PATH))
    index_ro = faiss.clone_index(index_rw)
else:
    # 如果索引不存在，创建一个新的
    logger.info("创建新索引")
    quantizer = faiss.IndexFlatIP(1024)  # Chinese-CLIP维度是1024
    index_rw = faiss.IndexIVFFlat(quantizer, 1024, 100, faiss.METRIC_INNER_PRODUCT)
    index_ro = faiss.clone_index(index_rw)

rw_lock = threading.Lock()

# ----------------- 批量参数 -----------------
BATCH_SIZE = 50
FLUSH_SEC = 3
pending_rows, pending_vecs = [], []

# ----------------- 后台 flush -----------------
def flush_batch(conn, index, rows, vecs):
    if not rows:
        logger.debug("没有待处理的数据")
        return
        
    logger.info(f"准备刷新 {len(rows)} 个待处理项")
    with rw_lock:
        cur = conn.cursor()
        ids = []
        successful_rows = []
        successful_vecs = []
        
        for i, (sha, p, m, vec_bytes) in enumerate(rows):
            try:
                cur.execute(
                    "INSERT OR IGNORE INTO image_meta(sha256,path,mtime,vector) VALUES (?,?,?,?)",
                    (sha, p, m, vec_bytes))
                if cur.lastrowid:
                    ids.append(cur.lastrowid)
                    successful_rows.append((sha, p, m, vec_bytes))
                    successful_vecs.append(vecs[i])
                    logger.debug(f"插入记录: {p} -> ID: {cur.lastrowid}")
            except Exception as e:
                logger.error(f"插入数据库失败 {p}: {e}")
                
        conn.commit()
        
        if ids:
            try:
                # 确保向量和ID数量匹配
                if len(successful_vecs) != len(ids):
                    logger.error(f"向量数量 {len(successful_vecs)} 和 ID 数量 {len(ids)} 不匹配")
                    # 使用较小的数量
                    min_len = min(len(successful_vecs), len(ids))
                    if min_len > 0:
                        vecs_np = np.vstack(successful_vecs[:min_len]).astype("float32")
                        index_rw.add_with_ids(vecs_np, np.array(ids[:min_len], dtype=np.int64))
                else:
                    vecs_np = np.vstack(successful_vecs).astype("float32")
                    index_rw.add_with_ids(vecs_np, np.array(ids, dtype=np.int64))
                    
                faiss.write_index(index_rw, str(INDEX_PATH))
                index_ro = faiss.clone_index(index_rw)
                logger.info(f"成功刷新 {len(ids)} 个项目到索引")
                
                # 2D 增量
                for rid in ids:
                    try:
                        run(["python", "update_2d.py", "--add", str(rid)], check=False)
                        logger.debug(f"更新2D坐标: ID {rid}")
                    except Exception as e:
                        logger.error(f"更新2D坐标失败 ID {rid}: {e}")
            except Exception as e:
                logger.error(f"更新索引失败: {e}")
        else:
            logger.info("没有新记录需要插入")
            
        pending_rows.clear()
        pending_vecs.clear()

# ----------------- 碎片整理 -----------------
def compact_worker():
    while True:
        time.sleep(3600)
        with rw_lock:
            try:
                logger.info("开始索引碎片整理...")
                tmp = INDEX_PATH.with_suffix(".compact")
                faiss.write_index(index_rw, str(tmp))
                idx2 = faiss.read_index(str(tmp))
                idx2.merge_ondisk()
                faiss.write_index(idx2, str(INDEX_PATH))
                index_rw = idx2
                index_ro = faiss.clone_index(index_rw)
                logger.info("索引碎片整理完成")
            except Exception as e:
                logger.error(f"索引碎片整理失败: {e}")

threading.Thread(target=compact_worker, daemon=True).start()

# ----------------- 事件处理 -----------------
last_processed_files = {}
last_processed_time = time.time()


class ProHandler(FileSystemEventHandler):
    EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP"}

    def _is_img(self, p): 
        is_img = p.suffix.lower() in self.EXT
        logger.debug(f"检查文件 {p}: 是否是图片 = {is_img}")
        return is_img

    def on_created(self, e):
        logger.info(f"文件创建事件: {e.src_path}")
        if not e.is_directory and self._is_img(Path(e.src_path)):
            # 避免短时间内重复处理同一文件
            current_time = time.time()
            if e.src_path in last_processed_files and current_time - last_processed_files[e.src_path] < 5:
                logger.info(f"跳过最近处理过的文件: {e.src_path}")
                return
            last_processed_files[e.src_path] = current_time
            # 清理过期的记录（超过10分钟）
            for path in list(last_processed_files.keys()):
                if current_time - last_processed_files[path] > 600:
                    del last_processed_files[path]
            logger.info(f"处理新图片: {e.src_path}")
            self._upsert(Path(e.src_path))

    def on_modified(self, e):
        logger.info(f"文件修改事件: {e.src_path}")
        if not e.is_directory and self._is_img(Path(e.src_path)):
            # 避免短时间内重复处理同一文件
            current_time = time.time()
            if e.src_path in last_processed_files and current_time - last_processed_files[e.src_path] < 5:
                logger.info(f"跳过最近处理过的文件: {e.src_path}")
                return
            last_processed_files[e.src_path] = current_time
            # 清理过期的记录（超过10分钟）
            for path in list(last_processed_files.keys()):
                if current_time - last_processed_files[path] > 600:
                    del last_processed_files[path]
            logger.info(f"处理修改的图片: {e.src_path}")
            self._upsert(Path(e.src_path))

    def on_moved(self, e):
        logger.info(f"文件移动事件: {e.src_path} -> {e.dest_path}")
        if not e.is_directory and self._is_img(Path(e.dest_path)):
            logger.info(f"处理移动到的图片: {e.dest_path}")
            self._upsert(Path(e.dest_path))
        if not e.is_directory and self._is_img(Path(e.src_path)):
            logger.info(f"处理移动前的图片: {e.src_path}")
            self._delete(Path(e.src_path))
        if e.is_directory:
            logger.info(f"目录移动事件: {e.src_path} -> {e.dest_path}")
            self._scan_folder(Path(e.dest_path))

    def on_deleted(self, e):
        logger.info(f"文件删除事件: {e.src_path}")
        if not e.is_directory and self._is_img(Path(e.src_path)):
            logger.info(f"处理删除的图片: {e.src_path}")
            self._delete(Path(e.src_path))

    def _upsert(self, path: Path):
        try:
            logger.info(f"开始处理图片: {path}")
            if not path.exists():
                logger.warning(f"文件不存在: {path}")
                return
            
            # 检查图片是否已经在数据库中
            cur = conn.cursor()
            cur.execute("SELECT id FROM image_meta WHERE path=?", (str(path.resolve()),))
            if cur.fetchone():
                logger.info(f"图片已存在于数据库中，跳过: {path}")
                return
            
            img_vec = encode_image(path)
            if img_vec is None:
                logger.warning(f"图片编码失败: {path}")
                return
        
            # 对于增量索引，我们没有文本描述，所以使用空文本
            txt_vec = encode_text("")
            vec = combine_vectors(img_vec, txt_vec)
        
            if vec is None:
                logger.warning(f"向量合并失败: {path}")
                return
            
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            mtime = path.stat().st_mtime
        
            logger.info(f"准备添加图片到待处理队列: {path}")
            pending_rows.append((sha, str(path.resolve()), mtime, vec.tobytes()))
            pending_vecs.append(vec)
        
            logger.info(f"当前待处理队列大小: {len(pending_rows)}/{BATCH_SIZE}")
            if len(pending_rows) >= BATCH_SIZE:
                logger.info("达到批量大小，触发立即刷新")
                flush_batch()
            
        except Exception as e:
            logger.error(f"处理图片失败 {path}: {e}")

    def _delete(self, path: Path):
        try:
            logger.info(f"开始删除图片: {path}")
            cur = conn.cursor()
            cur.execute("SELECT id FROM image_meta WHERE path=?", (str(path.resolve()),))
            row = cur.fetchone()
            if row:
                idx = row[0]
                with rw_lock:
                    index_rw.remove_ids(np.array([idx], dtype=np.int64))
                    cur.execute("DELETE FROM image_meta WHERE id=?", (idx,))
                    conn.commit()
                    faiss.write_index(index_rw, str(INDEX_PATH))
                    index_ro = faiss.clone_index(index_rw)
                    run(["python", "update_2d.py", "--del", str(idx)], check=False)
                logger.info(f"删除图片: {path.name} ID={idx}")
            else:
                logger.warning(f"未找到要删除的图片: {path}")
        except Exception as e:
            logger.error(f"删除图片失败 {path}: {e}")

    def _scan_folder(self, root: Path):
        logger.info(f"开始扫描文件夹: {root}")
        img_count = 0
        new_count = 0
    
        # 获取数据库中已存在的所有路径（一次性获取）
        cur = conn.cursor()
        cur.execute("SELECT path FROM image_meta")
        existing_paths = {row[0] for row in cur.fetchall()}
    
        # 获取所有图片文件
        img_files = []
        for p in root.rglob("*"):
            if self._is_img(p):
                img_files.append(p)
    
        logger.info(f"找到 {len(img_files)} 张图片，开始检查哪些需要处理")
    
        for p in img_files:
            # 检查图片是否已经在数据库中
            if str(p.resolve()) in existing_paths:
                logger.debug(f"图片已存在于数据库中，跳过: {p}")
                continue
            
            logger.info(f"处理新图片: {p}")
            self._upsert(p)
            img_count += 1
            new_count += 1
            
        logger.info(f"文件夹扫描完成，处理了 {img_count} 张图片，其中 {new_count} 张是新图片")

# ----------------- 启动入口 -----------------
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("用法: python watcher_pro.py <图片目录>")
        sys.exit(1)

    folder = Path(sys.argv[1])
    if not folder.exists():
        print(f"目录不存在: {folder}")
        sys.exit(1)

    # 初始扫描文件夹
    logger.info(f"开始初始扫描文件夹: {folder}")
    handler = ProHandler()
    handler._scan_folder(folder)

    obs = Observer()
    obs.schedule(handler, folder, recursive=True)
    obs.start()
    logger.info(f"🔍 开始监控文件夹: {folder} (Ctrl+C 退出)")
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("收到中断信号，停止监控")
        obs.stop()
    obs.join()
    conn.close()
    logger.info("监控程序已退出")