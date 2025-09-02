# scripts/check_core_versions.py
#!/usr/bin/env python3
"""
核心文件版本检查脚本
验证所有核心文件的关键功能是否存在
"""
import ast
import importlib.util
from pathlib import Path

def check_file_contains_functions(file_path, required_functions):
    """检查文件是否包含所需的函数"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    try:
        tree = ast.parse(content)
    except SyntaxError as e:
        print(f"语法错误在 {file_path}: {e}")
        return False
    
    # 提取所有函数名
    function_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            function_names.add(node.name)
    
    # 检查所需函数是否存在
    missing_functions = []
    for func in required_functions:
        if func not in function_names:
            missing_functions.append(func)
    
    if missing_functions:
        print(f"在 {file_path} 中缺少函数: {', '.join(missing_functions)}")
        return False
    
    return True

def check_file_contains_classes(file_path, required_classes):
    """检查文件是否包含所需的类"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    try:
        tree = ast.parse(content)
    except SyntaxError as e:
        print(f"语法错误在 {file_path}: {e}")
        return False
    
    # 提取所有类名
    class_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            class_names.add(node.name)
    
    # 检查所需类是否存在
    missing_classes = []
    for cls in required_classes:
        if cls not in class_names:
            missing_classes.append(cls)
    
    if missing_classes:
        print(f"在 {file_path} 中缺少类: {', '.join(missing_classes)}")
        return False
    
    return True

def check_imports(file_path, required_imports):
    """检查文件是否包含所需的导入"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查导入语句
    missing_imports = []
    for imp in required_imports:
        if imp not in content:
            missing_imports.append(imp)
    
    if missing_imports:
        print(f"在 {file_path} 中缺少导入: {', '.join(missing_imports)}")
        return False
    
    return True

def main():
    """主检查函数"""
    print("开始检查核心文件版本一致性...")
    
    # 定义需要检查的文件及其要求
    file_requirements = {
        "core/clip_chinese.py": {
            "functions": ["load_chinese_clip_cached", "scan", "search_text", "search_image", "search_mix"],
            "classes": [],
            "imports": ["from .fusion_optimized import", "from .query_enhancer import", "from .unified_cache import"]
        },
        "core/fusion_optimized.py": {
            "functions": ["weighted_average", "normalized_weighted", "dynamic_weighting_improved", "fuse_with_cache"],
            "classes": ["OptimizedVectorFusion"],
            "imports": ["import numpy as np", "import logging"]
        },
        "core/query_enhancer.py": {
            "functions": ["expand_query"],
            "classes": ["QueryEnhancer"],
            "imports": ["import json", "from pathlib import Path"]
        },
        "core/batch_processor.py": {
            "functions": ["encode_images_batch", "encode_texts_batch"],
            "classes": ["BatchProcessor"],
            "imports": ["from .unified_cache import", "from .metrics import"]
        },
        "core/unified_cache.py": {
            "functions": ["get", "set", "save"],
            "classes": ["UnifiedCache"],
            "imports": ["import pickle", "import hashlib"]
        },
        "core/rerank.py": {
            "functions": ["rerank", "init_reranker"],
            "classes": ["ChineseCLIPReranker"],
            "imports": ["import torch", "import numpy as np"]
        },
        "core/metrics.py": {
            "functions": ["perf_timer", "record_topk_hit", "get_performance_stats"],
            "classes": [],
            "imports": ["import time", "import psutil"]
        },
        "core/multi_strategy.py": {
            "functions": ["fuse_with_multi_strategy"],
            "classes": ["MultiStrategyFusionSystem"],
            "imports": ["from .fusion_optimized import", "from config.system_config import"]
        },
        "config/system_config.py": {
            "functions": [],
            "classes": ["SystemConfig"],
            "imports": ["from dataclasses import dataclass", "from pathlib import Path"]
        }
    }
    
    all_ok = True
    
    for file_path, requirements in file_requirements.items():
        path = Path(file_path)
        if not path.exists():
            print(f"文件不存在: {file_path}")
            all_ok = False
            continue
        
        print(f"\n检查 {file_path}:")
        
        # 检查函数
        if requirements["functions"]:
            if not check_file_contains_functions(path, requirements["functions"]):
                all_ok = False
        
        # 检查类
        if requirements["classes"]:
            if not check_file_contains_classes(path, requirements["classes"]):
                all_ok = False
        
        # 检查导入
        if requirements["imports"]:
            if not check_imports(path, requirements["imports"]):
                all_ok = False
    
    if all_ok:
        print("\n✅ 所有核心文件版本一致性检查通过!")
    else:
        print("\n❌ 核心文件版本一致性检查未通过，请修复上述问题!")
    
    return all_ok

if __name__ == "__main__":
    main()