#!/usr/bin/env python3
"""
可靠的系统化测试，只使用经过验证的融合方法
"""
import subprocess
import json
import time
from pathlib import Path
import pandas as pd

# 测试用例
test_cases = [
    # 纯文本查询
    {"id": "T1", "query": "狗", "image": None, "description": "纯文本查询：狗"},
    {"id": "T2", "query": "猫", "image": None, "description": "纯文本查询：猫"},
    {"id": "T3", "query": "海边", "image": None, "description": "纯文本查询：海边"},
    
    # 纯图像查询
    {"id": "I1", "query": None, "image": "data/images/000001.jpg", "description": "纯图像查询：雪地柯基"},
    {"id": "I2", "query": None, "image": "data/images/000003.jpg", "description": "纯图像查询：边境牧羊犬"},
    {"id": "I3", "query": None, "image": "data/images/000005.jpg", "description": "纯图像查询：海边小狗"},
    
    # 混合查询
    {"id": "M1", "query": "狗", "image": "data/images/000001.jpg", "description": "混合查询：狗 + 雪地柯基"},
    {"id": "M2", "query": "海边", "image": "data/images/000005.jpg", "description": "混合查询：海边 + 海边小狗"},
    {"id": "M3", "query": "猫", "image": "data/images/000002.jpg", "description": "混合查询：猫 + 猫咪图片"},
]

# 只使用可靠的方法
fusion_methods = ["weighted", "normalized", "max_pooling", "min_pooling"]

# 权重组合
weight_combinations = [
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

def main():
    """主测试函数"""
    all_results = {}
    
    # 创建进度跟踪
    total_tests = len(test_cases) * len(fusion_methods) * len(weight_combinations)
    completed = 0
    
    print(f"开始可靠的系统化测试，共 {total_tests} 个测试组合")
    
    for test_case in test_cases:
        case_id = test_case["id"]
        query = test_case["query"]
        image = test_case["image"]
        description = test_case["description"]
        
        print(f"\n=== 测试用例 {case_id}: {description} ===")
        
        case_results = {}
        
        for method in fusion_methods:
            method_results = {}
            
            for w_text, w_img in weight_combinations:
                # 对于纯文本或纯图像查询，权重不影响结果，跳过重复测试
                if (query is None or image is None) and (w_text, w_img) != (0.5, 0.5):
                    continue
                
                print(f"  方法: {method}, 权重: 文本={w_text}, 图像={w_img}")
                
                result = run_search(query, image, w_text, w_img, method)
                method_results[f"w_text={w_text}_w_img={w_img}"] = result
                
                completed += 1
                progress = completed / total_tests * 100
                print(f"  进度: {progress:.1f}% ({completed}/{total_tests})")
            
            case_results[method] = method_results
        
        all_results[case_id] = {
            "description": description,
            "query": query,
            "image": image,
            "results": case_results
        }
    
    # 保存原始结果
    with open("systematic_test_results_reliable_raw.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    # 提取关键指标进行分析
    analysis_data = []
    
    for case_id, case_data in all_results.items():
        for method, method_data in case_data["results"].items():
            for weight, weight_data in method_data.items():
                if not weight_data["success"]:
                    continue
                
                # 提取前3个结果的分数
                top_scores = [score for score, _ in weight_data["results"][:3]]
                
                analysis_data.append({
                    "case_id": case_id,
                    "description": case_data["description"],
                    "query_type": "文本" if case_data["image"] is None else ("图像" if case_data["query"] is None else "混合"),
                    "method": method,
                    "weight": weight,
                    "top1_score": top_scores[0] if len(top_scores) > 0 else 0,
                    "top3_avg_score": sum(top_scores) / len(top_scores) if top_scores else 0,
                    "response_time": weight_data["time"]
                })
    
    # 转换为DataFrame并保存
    df = pd.DataFrame(analysis_data)
    df.to_csv("systematic_test_analysis_reliable.csv", index=False, encoding="utf-8")
    
    print(f"\n测试完成！")
    print(f"原始结果保存到: systematic_test_results_reliable_raw.json")
    print(f"分析数据保存到: systematic_test_analysis_reliable.csv")

if __name__ == "__main__":
    main()