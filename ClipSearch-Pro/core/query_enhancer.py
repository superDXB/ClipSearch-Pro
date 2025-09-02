# core/query_enhancer.py
"""
电商服装查询增强器
针对服装数据优化的查询扩展
"""
import json
import random
from pathlib import Path

# 电商服装同义词表 
SYNONYM_DICT = {
    # 服装类别
    "连衣裙": ["裙子", "连身裙", "dress", "裙装", "女裙"],
    "短裤": ["热裤", "shorts", "短装裤", "夏季短裤"],
    "牛仔裤": ["牛仔", "denim", "jeans", "牛仔服", "丹宁裤"],
    "T恤": ["T恤衫", "tee", "t-shirt", "短袖", "汗衫"],
    "衬衫": ["衬衣", "shirt", "商务衬衫", "正装衬衫"],
    "外套": ["外衣", "皮衣", "jacket", "coat", "夹克", "大衣"],
    "卫衣": ["运动衫", "sweatshirt", " hoodie", "休闲卫衣"],
    "毛衣": ["针织衫", "sweater", "毛线衣", "针织外套"],
    
    # 季节
    "夏季": ["夏天", "夏日", "夏装", "夏季新款", "summer"],
    "冬季": ["冬天", "冬日", "冬装", "冬季新款", "winter"],
    "春季": ["春天", "春日", "春装", "春季新款", "spring"],
    "秋季": ["秋天", "秋日", "秋装", "秋季新款", "autumn", "fall"],
    
    # 风格
    "韩版": ["韩系", "韩国", "korean style", "韩风"],
    "欧美": ["欧式", "西方", "western style", "欧美风"],
    "日系": ["日式", "日本", "japanese style", "日式风格"],
    "复古": ["复古风", "vintage", "怀旧", "经典"],
    "简约": ["简单", "简洁", "minimalist", "极简"],
    "休闲": ["casual", "日常", "便装", "轻松"],
    "正式": ["formal", "正装", "商务", "职业"],
    "运动": ["sports", "运动风", " athletic", "健身"],
    
    # 属性特征
    "高腰": ["高腰设计", "high waist", "高腰款"],
    "显瘦": ["修身", "瘦身", "slim", "slimming", "收腰"],
    "宽松": ["阔型", "oversize", "宽松款", "宽大"],
    "紧身": ["贴身", "fitted", "紧身款", "塑身"],
    "百搭": ["易搭配", "versatile", "多用途", "通用"],
    "新款": ["新品", "new arrival", "latest", "最新"],
    
    # 材质
    "棉": ["纯棉", "cotton", "全棉"],
    "丝": ["丝绸", "silk", "丝质"],
    "羊毛": ["羊绒", "wool", "毛呢"],
    "涤纶": ["聚酯纤维", "polyester", "化纤"],
    "尼龙": ["nylon", "尼龙面料"],
    "皮革": ["皮", "leather", "皮质"],
    "牛仔布": ["denim fabric", "丹宁布"],
    
    # 颜色
    "黑色": ["黑", "black"],
    "白色": ["白", "white"],
    "红色": ["红", "酒红", "red"],
    "蓝色": ["蓝", "雾霾蓝", "blue"],
    "绿色": ["绿", "牛油果绿", "green"],
    "黄色": ["黄", "枯叶黄", "yellow"],
    "粉色": ["粉", "裸粉", "pink"],
    "灰色": ["灰", "gray", "grey"],
    "紫色": ["紫", "香芋紫", "purple"],
    "棕色": ["棕", "brown"],
    
    # 电商常用营销词汇
    "爆款": ["热门", "热卖", "popular", "畅销"],
    "明星同款": ["明星款", "celebrity style", "名人同款"],
    "限量": ["限量版", "limited edition", "限定"],
    "特价": ["优惠", "打折", "sale", "促销"],
    "包邮": ["免邮", "free shipping", "免费送货"],
    "新品": ["新款", "new", "最新款"],
    "清仓": ["甩卖", "清货", "clearance"],
}

CACHE_FILE = Path("cache/query_expansion.json")

class QueryEnhancer:
    def __init__(self):
        CACHE_FILE.parent.mkdir(exist_ok=True)
        self.cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}

    def expand_query(self, text: str) -> str:
        """扩展查询 - 针对电商服装数据优化"""
        if text in self.cache:
            return self.cache[text]

        # 1. 同义词扩展
        tokens = text.split()
        expanded = list(set(tokens))  # 去重
        
        # 为每个token添加同义词
        for tok in tokens:
            # 检查完整匹配
            if tok in SYNONYM_DICT:
                expanded.extend(SYNONYM_DICT[tok])
            
            # 检查部分匹配（对于包含符号的词，如【显瘦神器】）
            for key in SYNONYM_DICT:
                if key in tok and key != tok:
                    expanded.extend(SYNONYM_DICT[key])
        
        # 去重
        expanded = list(set(expanded))
        
        # 2. 针对电商数据的特殊处理
        # 提取关键词并确保它们在扩展列表中
        fashion_keywords = self.extract_fashion_keywords(text)
        for keyword in fashion_keywords:
            if keyword not in expanded:
                expanded.append(keyword)
        
        # 3. 随机打乱并限制长度
        random.shuffle(expanded)
        
        # 限制扩展长度，避免查询过长
        max_expansion = 12
        if len(expanded) > max_expansion:
            # 优先保留原始查询词
            original_tokens = set(tokens)
            prioritized = []
            
            # 先添加原始词
            for word in expanded:
                if word in original_tokens:
                    prioritized.append(word)
            
            # 再添加其他词直到达到限制
            for word in expanded:
                if word not in prioritized and len(prioritized) < max_expansion:
                    prioritized.append(word)
            
            expanded = prioritized
        
        new_query = " ".join(expanded)

        # 4. 写缓存
        self.cache[text] = new_query
        CACHE_FILE.write_text(json.dumps(self.cache, ensure_ascii=False, indent=2), encoding="utf-8")
        
        return new_query
    
    def extract_fashion_keywords(self, text: str) -> list:
        """从文本中提取服装相关的关键词"""
        keywords = []
        
        # 检查并添加服装类别关键词
        categories = ["连衣裙", "短裤", "牛仔裤", "T恤", "衬衫", "外套", "卫衣", "毛衣"]
        for category in categories:
            if category in text:
                keywords.append(category)
        
        # 检查并添加季节关键词
        seasons = ["春季", "夏季", "秋季", "冬季", "春天", "夏天", "秋天", "冬天"]
        for season in seasons:
            if season in text:
                keywords.append(season)
        
        # 检查并添加风格关键词
        styles = ["韩版", "欧美", "日系", "复古", "简约", "休闲", "正式", "运动"]
        for style in styles:
            if style in text:
                keywords.append(style)
        
        # 检查并添加属性关键词
        attributes = ["高腰", "显瘦", "宽松", "紧身", "百搭", "新款"]
        for attr in attributes:
            if attr in text:
                keywords.append(attr)
        
        # 检查并添加材质关键词
        materials = ["棉", "丝", "羊毛", "涤纶", "尼龙", "皮革", "牛仔布"]
        for material in materials:
            if material in text:
                keywords.append(material)
        
        return list(set(keywords))  # 去重

# 全局查询增强器实例
query_enhancer = QueryEnhancer()