# core/batch_processor.py
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import logging
from PIL import Image

# 使用相对导入
from .unified_cache import unified_cache
from .metrics import perf_timer

logger = logging.getLogger(__name__)

class BatchProcessor:
    def __init__(self, model, preprocess, tokenize, device):
        self.model = model
        self.preprocess = preprocess
        self.tokenize = tokenize
        self.device = device
    
    @perf_timer
    def encode_images_batch(self, image_paths):
        """批量编码图像"""
        results = []
        for path in tqdm(image_paths, desc="编码图像"):
            try:
                # 检查缓存
                cached = unified_cache.get("image", path)
                if cached is not None:
                    results.append(cached)
                    continue
                    
                img = Image.open(path).convert("RGB")
                img_tensor = self.preprocess(img).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    image_features = self.model.encode_image(img_tensor)
                    image_features = image_features / image_features.norm(dim=1, keepdim=True)
                vec = image_features.squeeze(0).cpu().numpy().astype("float32")
                
                # 保存到缓存
                unified_cache.set("image", path, vec)
                results.append(vec)
            except Exception as e:
                logger.warning(f"跳过图片 {path}: {e}")
                results.append(None)
        
        return results
    
    @perf_timer
    def encode_texts_batch(self, texts):
        """批量编码文本"""
        results = []
        for text in tqdm(texts, desc="编码文本"):
            try:
                if not text or not text.strip():
                    results.append(None)
                    continue
                    
                # 检查缓存
                cached = unified_cache.get("text", text)
                if cached is not None:
                    results.append(cached)
                    continue
                    
                text_tensor = self.tokenize([text]).to(self.device)
                with torch.no_grad():
                    text_features = self.model.encode_text(text_tensor)
                    text_features = text_features / text_features.norm(dim=1, keepdim=True)
                vec = text_features.squeeze(0).cpu().numpy().astype("float32")
                
                # 保存到缓存
                unified_cache.set("text", text, vec)
                results.append(vec)
            except Exception as e:
                logger.warning(f"跳过文本 '{text[:50]}...': {e}")
                results.append(None)
        
        return results