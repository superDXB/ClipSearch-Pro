# core/query_analyzer.py
"""
查询分析器
深度分析查询内容和意图
"""
import re
import jieba
from typing import Dict, Any

from .query_enhancer import query_enhancer
from .query_models import QueryAnalysis  # 修改导入

class QueryAnalyzer:
    def __init__(self):
        # 预编译正则表达式
        self.color_pattern = re.compile(r'(黑色|白色|红色|蓝色|绿色|黄色|粉色|紫色|灰色|棕色)')
        self.style_pattern = re.compile(r'(韩版|欧美|日系|复古|简约|休闲|正式|运动)')
        # 扩展材质模式以匹配更多变体
        self.material_pattern = re.compile(r'(棉[质]?|丝[质]?|羊毛|涤纶|尼龙|皮革|牛仔[布]?)')
        
    def analyze(self, query_text: str = None, query_image: str = None) -> QueryAnalysis:
        """分析查询内容"""
        query_type = self._determine_query_type(query_text, query_image)
        text_complexity = self._calculate_complexity(query_text) if query_text else 0
        visual_importance = self._calculate_visual_importance(query_text, query_image)
        entities = self._extract_entities(query_text) if query_text else []
        
        # 延迟导入，避免循环依赖
        from .query_enhancer import query_enhancer
        expanded_query = query_enhancer.expand_query(query_text) if query_text else ""
        
        return QueryAnalysis(
            query_type=query_type,
            text_complexity=text_complexity,
            visual_importance=visual_importance,
            entities=entities,
            expanded_query=expanded_query
        )
    
    def _determine_query_type(self, query_text: str, query_image: str) -> str:
        """确定查询类型"""
        if query_text and not query_image:
            return "text_only"
        elif query_image and not query_text:
            return "image_only"
        elif query_text and query_image:
            return "mixed"
        else:
            return "unknown"
    
    def _calculate_complexity(self, query_text: str) -> float:
        """计算查询文本复杂度"""
        # 基于词数、实体数量、句型复杂度等
        words = list(jieba.cut(query_text))
        word_count = len(words)
        entity_count = len(self._extract_entities(query_text))
        
        # 简单复杂度计算：0-1之间的值
        complexity = min(word_count * 0.1 + entity_count * 0.2, 1.0)
        return round(complexity, 2)
    
    def _calculate_visual_importance(self, query_text: str, query_image: str) -> float:
        """计算视觉重要性"""
        if query_image:
            return 0.8  # 有图像时视觉重要性高
        
        if not query_text:
            return 0.5  # 默认值
        
        # 基于文本内容判断视觉重要性
        visual_keywords = ['图片', '图像', '颜色', '款式', '样式', '设计', '外观']
        has_visual_keyword = any(keyword in query_text for keyword in visual_keywords)
        
        return 0.7 if has_visual_keyword else 0.3
    
    def _extract_entities(self, query_text: str) -> list:
        """提取查询中的关键实体"""
        entities = []
        
        # 使用分词提高准确性
        words = list(jieba.cut(query_text))
        
        # 提取颜色
        colors = self.color_pattern.findall(query_text)
        for color in colors:
            # 检查颜色是否出现在任何分词中
            if any(color in word for word in words):
                entities.append({'type': 'color', 'value': color})
        
        # 提取风格
        styles = self.style_pattern.findall(query_text)
        for style in styles:
            # 检查风格是否出现在任何分词中
            if any(style in word for word in words):
                entities.append({'type': 'style', 'value': style})
        
        # 提取材质
        materials = self.material_pattern.findall(query_text)
        for material in materials:
            # 检查材质是否出现在任何分词中
            if any(material in word for word in words):
                # 规范化材质值（去除可能的后缀）
                normalized_material = self._normalize_material(material)
                entities.append({'type': 'material', 'value': normalized_material})
        
        return entities

    def _normalize_material(self, material: str) -> str:
        """规范化材质值"""
        # 映射材质变体到标准形式
        material_map = {
            '棉质': '棉',
            '棉': '棉',
            '丝质': '丝',
            '丝': '丝',
            '牛仔布': '牛仔',
            '牛仔': '牛仔',
            # 添加更多映射...
        }
        return material_map.get(material, material)
    
    def _expand_query(self, query_text: str) -> str:
        """扩展查询（使用现有的query_enhancer）"""
        return query_enhancer.expand_query(query_text)