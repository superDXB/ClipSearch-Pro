# phase4_final_evaluation.py
#!/usr/bin/env python3
"""
第四阶段：最终评估与选择
综合评估所有测试结果，选择最优融合策略
"""
import json
import pandas as pd
from phase1_basic_fusion_screening import evaluate_method_performance

def load_all_results():
    """加载所有阶段的结果"""
    results = {}
    
    # 加载第一阶段结果
    with open("phase1_basic_fusion_results.json", "r", encoding="utf-8") as f:
        phase1 = json.load(f)
        results["phase1"] = phase1
    
    # 加载第二阶段结果
    with open("phase2_advanced_fusion_results.json", "r", encoding="utf-8") as f:
        phase2 = json.load(f)
        results["phase2"] = phase2
    
    # 加载第三阶段结果
    with open("phase3_hybrid_fusion_results.json", "r", encoding="utf-8") as f:
        phase3 = json.load(f)
        results["phase3"] = phase3
    
    return results

def create_comprehensive_evaluation(results):
    """创建综合评估"""
    evaluation_data = []
    
    # 评估第一阶段方法
    phase1_metrics = evaluate_method_performance(results["phase1"])
    for method, metrics in phase1_metrics.items():
        evaluation_data.append({
            "strategy": f"basic_{method}",
            "avg_top1_score": metrics["avg_top1_score"],
            "avg_top3_score": metrics["avg_top3_score"],
            "avg_time": metrics["avg_time"],
            "success_rate": metrics["success_rate"],
            "composite_score": metrics["composite_score"]
        })
    
    # 评估第二阶段策略
    for case_id, case_data in results["phase2"].items():
        for base_method, method_data in case_data["results"].items():
            for strategy, result in method_data.items():
                if result["success"]:
                    top_scores = [score for score, _ in result["results"][:3]]
                    avg_top1 = top_scores[0] if top_scores else 0
                    avg_top3 = sum(top_scores) / len(top_scores) if top_scores else 0
                    
                    evaluation_data.append({
                        "strategy": f"advanced_{base_method}_{strategy}",
                        "avg_top1_score": avg_top1,
                        "avg_top3_score": avg_top3,
                        "avg_time": result["time"],
                        "success_rate": 1.0,
                        "composite_score": avg_top1 * 0.7 + avg_top3 * 0.3 - (result["time"] / 10)  # 简化计算
                    })
    
    # 评估第三阶段策略
    for case_id, case_data in results["phase3"].items():
        for strategy, result in case_data["results"].items():
            if result["success"]:
                top_scores = [score for score, _ in result["results"][:3]]
                avg_top1 = top_scores[0] if top_scores else 0
                avg_top3 = sum(top_scores) / len(top_scores) if top_scores else 0
                
                evaluation_data.append({
                    "strategy": f"hybrid_{strategy}",
                    "avg_top1_score": avg_top1,
                    "avg_top3_score": avg_top3,
                    "avg_time": result["time"],
                    "success_rate": 1.0,
                    "composite_score": avg_top1 * 0.7 + avg_top3 * 0.3 - (result["time"] / 10)  # 简化计算
                })
    
    return pd.DataFrame(evaluation_data)

def select_best_strategy(evaluation_df):
    """选择最佳策略"""
    # 按综合评分排序
    sorted_df = evaluation_df.sort_values("composite_score", ascending=False)
    
    # 选择前5种策略
    top_strategies = sorted_df.head(5)
    
    return top_strategies

def main():
    """主函数"""
    print("=== 第四阶段：最终评估与选择 ===")
    
    # 加载所有结果
    results = load_all_results()
    
    # 创建综合评估
    evaluation_df = create_comprehensive_evaluation(results)
    
    # 选择最佳策略
    best_strategies = select_best_strategy(evaluation_df)
    
    # 保存评估结果
    evaluation_df.to_csv("phase4_comprehensive_evaluation.csv", index=False, encoding="utf-8")
    best_strategies.to_csv("phase4_best_strategies.csv", index=False, encoding="utf-8")
    
    print("综合评估结果:")
    print(evaluation_df)
    
    print("\n最佳策略:")
    print(best_strategies)
    
    print(f"\n=== 第四阶段完成 ===")
    print(f"综合评估保存到: phase4_comprehensive_evaluation.csv")
    print(f"最佳策略保存到: phase4_best_strategies.csv")

if __name__ == "__main__":
    main()