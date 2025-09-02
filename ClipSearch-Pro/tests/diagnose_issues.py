# diagnose_issues.py
#!/usr/bin/env python3
"""
诊断融合策略问题
"""
import pandas as pd
import numpy as np
import json

def diagnose_fusion_issues():
    # 加载第四阶段评估结果
    df = pd.read_csv("phase4_comprehensive_evaluation.csv")
    
    # 分析 advanced_dynamic_attention_based 策略
    adv_dynamic = df[df['strategy'] == 'advanced_dynamic_attention_based']
    
    if adv_dynamic.empty:
        print("找不到 advanced_dynamic_attention_based 策略的数据")
        return
    
    print("advanced_dynamic_attention_based 策略分析:")
    print(adv_dynamic.to_string())
    
    # 分析不同查询类型的表现
    # 我们需要查看原始测试数据来了解在不同查询类型上的表现
    try:
        # 加载第一阶段数据（包含不同查询类型）
        with open("phase1_basic_fusion_results.json", "r", encoding="utf-8") as f:
            phase1_data = json.load(f)
        
        # 分析 dynamic 方法在不同查询类型上的表现
        text_scores = []
        image_scores = []
        mixed_scores = []
        
        for case_id, case_data in phase1_data.items():
            if 'dynamic' in case_data["results"]:
                method_data = case_data["results"]["dynamic"]
                
                for weight, weight_data in method_data.items():
                    if weight_data["success"] and weight_data["results"]:
                        top1_score = weight_data["results"][0][0]
                        
                        # 根据查询类型分类
                        if case_data["query"] and not case_data["image"]:
                            text_scores.append(top1_score)
                        elif case_data["image"] and not case_data["query"]:
                            image_scores.append(top1_score)
                        else:
                            mixed_scores.append(top1_score)
        
        print(f"\nDynamic 方法在不同查询类型上的平均Top1分数:")
        print(f"纯文本查询: {np.mean(text_scores) if text_scores else 0:.4f} (样本数: {len(text_scores)})")
        print(f"纯图像查询: {np.mean(image_scores) if image_scores else 0:.4f} (样本数: {len(image_scores)})")
        print(f"混合查询: {np.mean(mixed_scores) if mixed_scores else 0:.4f} (样本数: {len(mixed_scores)})")
        
    except Exception as e:
        print(f"加载详细数据时出错: {e}")

if __name__ == "__main__":
    diagnose_fusion_issues()