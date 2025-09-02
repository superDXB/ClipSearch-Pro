# phase1_basic_fusion_screening.py
#!/usr/bin/env python3
"""
第一阶段：基础融合方法筛选测试
测试所有基础融合方法，筛选出表现最好的3-4种
"""
import json
import time
import subprocess
import pandas as pd
from pathlib import Path
import numpy as np
from typing import List, Dict, Any

# 测试用例
TEST_CASES = [
    {"id": "T1", "query": "狗", "image": None, "description": "纯文本查询：狗"},
    {"id": "T2", "query": "猫", "image": None, "description": "纯文本查询：猫"},
    {"id": "T3", "query": "海边", "image": None, "description": "纯文本查询：海边"},
    {"id": "I1", "query": None, "image": "data/images/000001.jpg", "description": "纯图像查询：雪地柯基"},
    {"id": "I2", "query": None, "image": "data/images/000003.jpg", "description": "纯图像查询：边境牧羊犬"},
    {"id": "I3", "query": None, "image": "data/images/000005.jpg", "description": "纯图像查询：海边小狗"},
    {"id": "M1", "query": "狗", "image": "data/images/000001.jpg", "description": "混合查询：狗 + 雪地柯基"},
    {"id": "M2", "query": "海边", "image": "data/images/000005.jpg", "description": "混合查询：海边 + 海边小狗"},
    {"id": "M3", "query": "猫", "image": "data/images/000002.jpg", "description": "混合查询：猫 + 猫咪图片"},
]

# 所有基础融合方法
BASIC_METHODS = [
    "weighted", 
    "normalized", 
    "max_pooling", 
    "min_pooling", 
    "geometric", 
    "harmonic", 
    "dynamic"
]

# 权重组合
WEIGHT_COMBINATIONS = [
    (0.8, 0.2),  # 侧重文本
    (0.5, 0.5),  # 平衡
    (0.2, 0.8)   # 侧重图像
]

def run_search(query, image, w_text, w_img, method, topk=5):
    """执行搜索命令"""
    cmd = ["python", "clip_chinese.py", "search_mix"]
    
    if query:
        cmd.extend(["--query", query])
    if image:
        cmd.extend(["--image", image])
    
    cmd.extend(["--w_text", str(w_text)])
    cmd.extend(["--w_img", str(w_img)])
    cmd.extend(["--fusion_method", method])
    cmd.extend(["--topk", str(topk)])
    
    start_time = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        elapsed_time = time.time() - start_time
        
        # 解析结果
        results = []
        for line in result.stdout.strip().split('\n'):
            if line and ' ' in line:
                try:
                    score, path = line.split(' ', 1)
                    results.append((float(score), path.strip()))
                except:
                    continue
        
        return {
            "success": True,
            "results": results,
            "time": elapsed_time,
            "error": None
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "results": [],
            "time": 30,
            "error": "Timeout"
        }
    except Exception as e:
        return {
            "success": False,
            "results": [],
            "time": 0,
            "error": str(e)
        }

def evaluate_method_performance(results):
    """评估方法性能"""
    performance_metrics = {}
    
    for case_id, case_data in results.items():
        for method, method_data in case_data["results"].items():
            if method not in performance_metrics:
                performance_metrics[method] = {
                    "total_score": 0,
                    "total_time": 0,
                    "success_count": 0,
                    "failure_count": 0,
                    "top1_scores": [],
                    "top3_avg_scores": []
                }
            
            for weight, weight_data in method_data.items():
                if not weight_data["success"]:
                    performance_metrics[method]["failure_count"] += 1
                    continue
                
                performance_metrics[method]["success_count"] += 1
                performance_metrics[method]["total_time"] += weight_data["time"]
                
                # 提取前3个结果的分数
                top_scores = [score for score, _ in weight_data["results"][:3]]
                if top_scores:
                    performance_metrics[method]["top1_scores"].append(top_scores[0])
                    performance_metrics[method]["top3_avg_scores"].append(sum(top_scores) / len(top_scores))
    
    # 计算平均指标
    for method in performance_metrics:
        metrics = performance_metrics[method]
        if metrics["success_count"] > 0:
            metrics["avg_time"] = metrics["total_time"] / metrics["success_count"]
            metrics["success_rate"] = metrics["success_count"] / (metrics["success_count"] + metrics["failure_count"])
            metrics["avg_top1_score"] = sum(metrics["top1_scores"]) / len(metrics["top1_scores"]) if metrics["top1_scores"] else 0
            metrics["avg_top3_score"] = sum(metrics["top3_avg_scores"]) / len(metrics["top3_avg_scores"]) if metrics["top3_avg_scores"] else 0
            
            # 综合评分 (越高越好)
            # 权重: 成功率(30%) + 平均Top1分数(40%) - 平均时间(30%，归一化到0-1)
            max_time = max([m["avg_time"] for m in performance_metrics.values() if "avg_time" in m], default=1)
            normalized_time = 1 - (metrics["avg_time"] / max_time) if max_time > 0 else 1
            
            metrics["composite_score"] = (
                metrics["success_rate"] * 0.3 +
                metrics["avg_top1_score"] * 0.4 +
                normalized_time * 0.3
            )
        else:
            metrics["composite_score"] = 0
    
    return performance_metrics

def select_top_methods(performance_metrics, n=3):
    """选择表现最好的n种方法"""
    sorted_methods = sorted(
        performance_metrics.items(),
        key=lambda x: x[1]["composite_score"],
        reverse=True
    )
    
    return [method for method, _ in sorted_methods[:n]]

def main():
    """主测试函数"""
    all_results = {}
    
    print("=== 第一阶段：基础融合方法筛选测试 ===")
    print(f"测试方法: {', '.join(BASIC_METHODS)}")
    print(f"测试用例: {len(TEST_CASES)}个")
    
    total_tests = len(TEST_CASES) * len(BASIC_METHODS) * len(WEIGHT_COMBINATIONS)
    completed = 0
    
    for test_case in TEST_CASES:
        case_id = test_case["id"]
        query = test_case["query"]
        image = test_case["image"]
        description = test_case["description"]
        
        print(f"\n=== 测试用例 {case_id}: {description} ===")
        
        case_results = {}
        
        for method in BASIC_METHODS:
            print(f"  方法: {method}")
            method_results = {}
            
            for w_text, w_img in WEIGHT_COMBINATIONS:
                # 对于纯文本或纯图像查询，权重不影响结果，跳过重复测试
                if (query is None or image is None) and (w_text, w_img) != (0.5, 0.5):
                    continue
                
                print(f"    权重: 文本={w_text}, 图像={w_img}")
                
                result = run_search(query, image, w_text, w_img, method)
                method_results[f"w_text={w_text}_w_img={w_img}"] = result
                
                completed += 1
                progress = completed / total_tests * 100
                print(f"    进度: {progress:.1f}% ({completed}/{total_tests})")
            
            case_results[method] = method_results
        
        all_results[case_id] = {
            "description": description,
            "query": query,
            "image": image,
            "results": case_results
        }
    
    # 保存原始结果
    with open("phase1_basic_fusion_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    # 评估方法性能
    performance_metrics = evaluate_method_performance(all_results)
    
    # 保存性能评估结果
    with open("phase1_performance_metrics.json", "w", encoding="utf-8") as f:
        json.dump(performance_metrics, f, indent=2, ensure_ascii=False)
    
    # 选择表现最好的3种方法
    top_methods = select_top_methods(performance_metrics, 3)
    
    print(f"\n=== 第一阶段测试完成 ===")
    print(f"原始结果保存到: phase1_basic_fusion_results.json")
    print(f"性能评估保存到: phase1_performance_metrics.json")
    print(f"表现最好的3种方法: {', '.join(top_methods)}")
    
    # 保存筛选结果
    with open("phase1_top_methods.json", "w", encoding="utf-8") as f:
        json.dump(top_methods, f, indent=2, ensure_ascii=False)
    
    return top_methods

if __name__ == "__main__":
    top_methods = main()