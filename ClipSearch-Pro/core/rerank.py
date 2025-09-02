# core/rerank.py
import torch
import numpy as np
from pathlib import Path
from PIL import Image
import logging

# 更新导入路径
from config.system_config import cfg

logger = logging.getLogger(__name__)

class ChineseCLIPReranker:
    def __init__(self, model, preprocess, tokenize, device):
        self.model = model
        self.preprocess = preprocess
        self.tokenize = tokenize
        self.device = device
    
    def rerank(self, query, image_paths, topk=5):
        """
        使用Chinese-CLIP对搜索结果进行重排序
        """
        if not query or not image_paths:
            return []
        
        # 编码查询文本
        text_tensor = self.tokenize([query]).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(text_tensor)
            text_features = text_features / text_features.norm(dim=1, keepdim=True)
        
        # 编码所有候选图像
        image_features = []
        valid_paths = []
        
        for path in image_paths:
            try:
                img = Image.open(path).convert("RGB")
                img_tensor = self.preprocess(img).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    img_feat = self.model.encode_image(img_tensor)
                    img_feat = img_feat / img_feat.norm(dim=1, keepdim=True)
                image_features.append(img_feat.cpu().numpy())
                valid_paths.append(path)
            except Exception as e:
                logger.warning(f"重排序时无法处理图像 {path}: {e}")
                continue
        
        if not image_features:
            return []
        
        image_features = np.vstack(image_features)
        
        # 计算查询与每个图像的相似度
        similarities = np.dot(image_features, text_features.T).flatten()
        
        # 组合结果并排序
        results = list(zip(similarities, [str(p) for p in valid_paths]))
        results.sort(key=lambda x: x[0], reverse=True)
        
        return results[:topk]

# 全局重排序器实例
reranker = None

def init_reranker(model, preprocess, tokenize, device):
    """初始化重排序器"""
    global reranker
    reranker = ChineseCLIPReranker(model, preprocess, tokenize, device)

def rerank(query, paths, topk=5):
    """重排序函数接口"""
    global reranker
    if reranker is None:
        # 如果没有初始化，直接返回原始结果
        return [(1.0, str(p)) for p in paths][:topk]
    
    return reranker.rerank(query, paths, topk)