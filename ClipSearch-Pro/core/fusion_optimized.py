# core/fusion_optimized.py
import numpy as np
import logging
from sklearn.decomposition import PCA
from config.system_config import cfg

logger = logging.getLogger(__name__)

class OptimizedVectorFusion:
    def __init__(self):
        self.pca = None
        self.fusion_cache = {}
    
    def _get_cache_key(self, txt_vec, img_vec, w_text, w_img, method):
        """生成缓存键"""
        if txt_vec is None:
            txt_key = "None"
        else:
            txt_key = hash(txt_vec.tobytes())
        
        if img_vec is None:
            img_key = "None"
        else:
            img_key = hash(img_vec.tobytes())
        
        return f"{txt_key}_{img_key}_{w_text:.2f}_{w_img:.2f}_{method}"
    
    def weighted_average(self, txt_vec, img_vec, w_text=0.5, w_img=0.5):
        """加权平均融合"""
        # 确保向量不为零
        txt_norm = np.linalg.norm(txt_vec) if txt_vec is not None else 0
        img_norm = np.linalg.norm(img_vec) if img_vec is not None else 0
        
        if txt_norm == 0 and img_norm == 0:
            return np.zeros(1024, dtype=np.float32)  # 返回零向量
        
        # 应用权重
        s = w_text + w_img
        w_text_norm = w_text / s
        w_img_norm = w_img / s
        
        if txt_norm == 0:
            return (img_vec / img_norm) * w_img_norm
        
        if img_norm == 0:
            return (txt_vec / txt_norm) * w_text_norm
        
        # 正常加权平均
        vec = w_text_norm * (txt_vec / txt_norm) + w_img_norm * (img_vec / img_norm)
        return vec / np.linalg.norm(vec)
    
    def normalized_weighted(self, txt_vec, img_vec, w_text=0.5, w_img=0.5):
        """标准化后加权融合 - 修复版本"""
        # 确保向量不为零
        txt_norm = np.linalg.norm(txt_vec) if txt_vec is not None else 0
        img_norm = np.linalg.norm(img_vec) if img_vec is not None else 0
        
        if txt_norm == 0 and img_norm == 0:
            return np.zeros(1024, dtype=np.float32)  # 返回零向量
        
        # 分别归一化
        if txt_norm > 0:
            txt_normed = txt_vec / txt_norm
        else:
            txt_normed = np.zeros_like(img_vec) if img_vec is not None else np.zeros(1024, dtype=np.float32)
        
        if img_norm > 0:
            img_normed = img_vec / img_norm
        else:
            img_normed = np.zeros_like(txt_vec) if txt_vec is not None else np.zeros(1024, dtype=np.float32)
        
        # 应用权重
        s = w_text + w_img
        w_text_norm = w_text / s
        w_img_norm = w_img / s
        
        # 关键修复：使用归一化后的向量进行加权
        vec = w_text_norm * txt_normed + w_img_norm * img_normed
        
        # 确保结果不为零
        vec_norm = np.linalg.norm(vec)
        if vec_norm > 0:
            return vec / vec_norm
        else:
            return vec
    
    def max_pooling_optimized(self, txt_vec, img_vec, w_text=0.5, w_img=0.5):
        """优化后的最大池化融合"""
        # 确保向量不为零
        txt_norm = np.linalg.norm(txt_vec)
        img_norm = np.linalg.norm(img_vec)
        
        if txt_norm == 0 and img_norm == 0:
            return np.zeros_like(txt_vec) if txt_vec is not None else np.zeros_like(img_vec)
        
        # 应用权重并归一化
        if txt_norm > 0:
            weighted_txt = (txt_vec / txt_norm) * w_text
        else:
            weighted_txt = np.zeros_like(img_vec)
        
        if img_norm > 0:
            weighted_img = (img_vec / img_norm) * w_img
        else:
            weighted_img = np.zeros_like(txt_vec)
        
        # 最大池化
        vec = np.maximum(weighted_txt, weighted_img)
        
        # 归一化
        vec_norm = np.linalg.norm(vec)
        if vec_norm > 0:
            return vec / vec_norm
        else:
            return vec
    
    def min_pooling_optimized(self, txt_vec, img_vec, w_text=0.5, w_img=0.5):
        """优化后的最小池化融合"""
        # 确保向量不为零
        txt_norm = np.linalg.norm(txt_vec)
        img_norm = np.linalg.norm(img_vec)
        
        if txt_norm == 0 and img_norm == 0:
            return np.zeros_like(txt_vec) if txt_vec is not None else np.zeros_like(img_vec)
        
        # 应用权重并归一化
        if txt_norm > 0:
            weighted_txt = (txt_vec / txt_norm) * w_text
        else:
            weighted_txt = np.zeros_like(img_vec)
        
        if img_norm > 0:
            weighted_img = (img_vec / img_norm) * w_img
        else:
            weighted_img = np.zeros_like(txt_vec)
        
        # 最小池化
        vec = np.minimum(weighted_txt, weighted_img)
        
        # 归一化
        vec_norm = np.linalg.norm(vec)
        if vec_norm > 0:
            return vec / vec_norm
        else:
            return vec
    
    def geometric_mean(self, txt_vec, img_vec, w_text=0.5, w_img=0.5):
        """几何平均融合 - 修复版本"""
        # 处理零向量
        if txt_vec is None and img_vec is None:
            return None
        
        if txt_vec is None:
            txt_vec = np.zeros_like(img_vec)
        if img_vec is None:
            img_vec = np.zeros_like(txt_vec)
        
        # 确保向量不为零并归一化
        txt_norm = np.linalg.norm(txt_vec)
        img_norm = np.linalg.norm(img_vec)
        
        if txt_norm > 0:
            txt_normed = txt_vec / txt_norm
        else:
            txt_normed = np.zeros_like(txt_vec)
        
        if img_norm > 0:
            img_normed = img_vec / img_norm
        else:
            img_normed = np.zeros_like(img_vec)
        
        # 添加小常数防止零值
        epsilon = 1e-10
        
        # 在log空间计算几何平均，避免数值下溢
        log_txt = np.log(np.abs(txt_normed) + epsilon)
        log_img = np.log(np.abs(img_normed) + epsilon)
        
        # 加权几何平均
        log_result = w_text * log_txt + w_img * log_img
        result = np.exp(log_result)
        
        # 恢复符号
        sign_txt = np.sign(txt_normed)
        sign_img = np.sign(img_normed)
        result = result * (0.5 * sign_txt + 0.5 * sign_img)
        
        # 归一化结果
        result_norm = np.linalg.norm(result)
        if result_norm > 0:
            return result / result_norm
        else:
            return result
    
    def harmonic_mean(self, txt_vec, img_vec, w_text=0.5, w_img=0.5):
        """调和平均融合 - 优化版本"""
        # 处理零向量
        if txt_vec is None and img_vec is None:
            return None
        
        if txt_vec is None:
            txt_vec = np.zeros_like(img_vec)
        if img_vec is None:
            img_vec = np.zeros_like(txt_vec)
        
        # 确保向量不为零并归一化
        txt_norm = np.linalg.norm(txt_vec)
        img_norm = np.linalg.norm(img_vec)
        
        if txt_norm > 0:
            txt_normed = txt_vec / txt_norm
        else:
            txt_normed = np.zeros_like(txt_vec)
        
        if img_norm > 0:
            img_normed = img_vec / img_norm
        else:
            img_normed = np.zeros_like(img_vec)
        
        # 添加小常数防止除零
        epsilon = 1e-8
        
        # 计算加权调和平均
        # 对于接近零的值使用线性插值
        weight_sum = w_text + w_img
        if weight_sum == 0:
            return (txt_normed + img_normed) / 2
        
        # 对较小的值使用平滑处理
        txt_safe = np.where(np.abs(txt_normed) < epsilon, epsilon, txt_normed)
        img_safe = np.where(np.abs(img_normed) < epsilon, epsilon, img_normed)
        
        # 调和平均计算
        harmonic = weight_sum / (w_text/txt_safe + w_img/img_safe + epsilon)
        
        # 归一化
        harmonic_norm = np.linalg.norm(harmonic)
        if harmonic_norm > 0:
            return harmonic / harmonic_norm
        else:
            return harmonic
    
    def dynamic_weighting_improved(self, txt_vec, img_vec, query_text=None, query_image=None):
        """改进的动态权重融合策略"""
        # 分析查询内容特征，动态调整权重
        text_weight, image_weight = 0.5, 0.5
        
        # 纯文本查询
        if query_text and not query_image:
            text_weight = 0.9
            image_weight = 0.1
        
        # 纯图像查询
        elif query_image and not query_text:
            text_weight = 0.1
            image_weight = 0.9
        
        # 混合查询
        elif query_text and query_image:
            # 分析文本内容
            text_length = len(query_text) if query_text else 0
            
            # 根据文本长度和内容调整权重
            if text_length > 15:  # 长文本查询
                text_weight = 0.7
                image_weight = 0.3
            elif text_length > 5:  # 中等长度文本
                text_weight = 0.6
                image_weight = 0.4
            else:  # 短文本
                text_weight = 0.4
                image_weight = 0.6
                
            # 特定内容调整
            query_text_lower = query_text.lower() if query_text else ""
            if "狗" in query_text_lower or "猫" in query_text_lower:
                text_weight += 0.1  # 对动物查询增加文本权重
                image_weight -= 0.1
            elif "海边" in query_text_lower or "天空" in query_text_lower:
                text_weight -= 0.1  # 对场景查询增加图像权重
                image_weight += 0.1
                
            # 确保权重在合理范围内
            text_weight = max(0.1, min(0.9, text_weight))
            image_weight = max(0.1, min(0.9, image_weight))
        
        return self.weighted_average(txt_vec, img_vec, text_weight, image_weight)
    
    def specialized_fusion(self, txt_vec, img_vec, query_text=None, query_image=None):
        """专用融合策略：为不同查询类型使用不同的融合方法"""
        # 纯文本查询 - 使用纯文本搜索
        if query_text and not query_image:
            if txt_vec is not None:
                return txt_vec / np.linalg.norm(txt_vec)  # 直接返回归一化的文本向量
            else:
                return None
        
        # 纯图像查询 - 使用纯图像搜索
        elif query_image and not query_text:
            if img_vec is not None:
                return img_vec / np.linalg.norm(img_vec)  # 直接返回归一化的图像向量
            else:
                return None
        
        # 混合查询 - 使用优化的动态权重
        else:
            return self.dynamic_weighting_improved(txt_vec, img_vec, query_text, query_image)
    
    def fuse_with_cache(self, txt_vec, img_vec, w_text=1.0, w_img=1.0, method="weighted", query_text=None, query_image=None):
        """带缓存的融合"""
        cache_key = self._get_cache_key(txt_vec, img_vec, w_text, w_img, method)
        
        if cache_key in self.fusion_cache:
            logger.debug("使用缓存的融合结果")
            return self.fusion_cache[cache_key]
        
        # 处理空向量情况
        if txt_vec is None and img_vec is None:
            return None
        
        # 创建一个虚拟向量用于融合
        if txt_vec is None:
            # 对于纯图像查询，创建一个与图像向量相同形状的零向量作为文本向量
            txt_vec = np.zeros_like(img_vec)
        
        if img_vec is None:
            # 对于纯文本查询，创建一个与文本向量相同形状的零向量作为图像向量
            img_vec = np.zeros_like(txt_vec)
        
        # 执行融合
        if method == "weighted":
            result = self.weighted_average(txt_vec, img_vec, w_text, w_img)
        elif method == "normalized":
            result = self.normalized_weighted(txt_vec, img_vec, w_text, w_img)
        elif method == "max_pooling":
            result = self.max_pooling_optimized(txt_vec, img_vec, w_text, w_img)
        elif method == "min_pooling":
            result = self.min_pooling_optimized(txt_vec, img_vec, w_text, w_img)
        elif method == "geometric":
            result = self.geometric_mean(txt_vec, img_vec, w_text, w_img)
        elif method == "harmonic":
            result = self.harmonic_mean(txt_vec, img_vec, w_text, w_img)
        elif method == "dynamic":
            result = self.dynamic_weighting(txt_vec, img_vec, query_text, query_image)
        elif method == "dynamic_improved":
            result = self.dynamic_weighting_improved(txt_vec, img_vec, query_text, query_image)
        elif method == "specialized":
            result = self.specialized_fusion(txt_vec, img_vec, query_text, query_image)
        else:
            logger.warning(f"未知融合方法: {method}, 使用加权平均替代")
            result = self.weighted_average(txt_vec, img_vec, w_text, w_img)
        
        # 确保结果不为零
        if np.linalg.norm(result) == 0:
            logger.warning(f"融合方法 {method} 返回零向量，使用加权平均替代")
            result = self.weighted_average(txt_vec, img_vec, w_text, w_img)
        
        # 缓存结果
        self.fusion_cache[cache_key] = result
        return result

# 全局融合器实例
optimized_fusion = OptimizedVectorFusion()

def fuse_vectors_optimized(txt_vec, img_vec, w_text=1.0, w_img=1.0, method="weighted", query_text=None, query_image=None):
    """
    优化的向量融合函数
    """
    return optimized_fusion.fuse_with_cache(txt_vec, img_vec, w_text, w_img, method, query_text, query_image)