#!/usr/bin/env python3
"""
人工评估搜索结果质量
"""
import json
import pandas as pd
from pathlib import Path

def load_results():
    """加载测试结果"""
    with open("systematic_test_results_raw.json", "r", encoding="utf-8") as f:
        return json.load(f)

def evaluate_results():
    """人工评估结果质量"""
    results = load_results()
    evaluations = []
    
    print("开始人工评估...")
    print("请对每个测试用例的相关性进行评分（1-5分），5分表示最相关")
    print("直接按回车跳过该测试用例")
    print("-" * 50)
    
    for case_id, case_data in results.items():
        print(f"\n用例 {case_id}: {case_data['description']}")
        print(f"查询: '{case_data['query']}', 图像: {case_data['image']}")
        
        for method, method_data in case_data["results"].items():
            print(f"\n方法: {method}")
            
            for weight, weight_data in method_data.items():
                if not weight_data["success"]:
                    print(f"  {weight}: 失败 - {weight_data['error']}")
                    continue
                
                print(f"  {weight}:")
                for i, (score, path) in enumerate(weight_data["results"][:3]):
                    filename = Path(path).name
                    print(f"    {i+1}. {score:.4f} {filename}")
                
                # 获取用户评分
                relevance = input("    相关性评分 (1-5, 直接回车跳过): ")
                
                if relevance:
                    try:
                        relevance_score = int(relevance)
                        if 1 <= relevance_score <= 5:
                            evaluations.append({
                                "case_id": case_id,
                                "method": method,
                                "weight": weight,
                                "relevance_score": relevance_score,
                                "top1_score": weight_data["results"][0][0] if weight_data["results"] else 0
                            })
                    except ValueError:
                        print("    输入无效，跳过")
    
    # 保存评估结果
    if evaluations:
        df = pd.DataFrame(evaluations)
        df.to_csv("manual_evaluation.csv", index=False, encoding="utf-8")
        print(f"\n评估完成！结果保存到 manual_evaluation.csv")
    else:
        print("\n未进行任何评估")

if __name__ == "__main__":
    evaluate_results()
    