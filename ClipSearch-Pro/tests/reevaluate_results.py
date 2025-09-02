# reevaluate_results.py
#!/usr/bin/env python3
"""
重新评估测试结果，使用更合理的评分算法
"""
import pandas as pd
import numpy as np

def reevaluate_with_better_scoring():
    # 加载第四阶段评估结果
    df = pd.read_csv("phase4_comprehensive_evaluation.csv")
    
    print("原始评估结果:")
    print(df.sort_values("composite_score", ascending=False).head(10).to_string())
    
    # 重新计算综合评分 - 更注重准确性
    # 新的评分公式: 0.6 * avg_top1_score + 0.4 * avg_top3_score - (avg_time / 5)
    # 这样时间惩罚更小，更注重准确性
    
    # 归一化时间分数 (0-1范围，1表示最快)
    max_time = df["avg_time"].max()
    min_time = df["avg_time"].min()
    time_range = max_time - min_time if max_time > min_time else 1
    
    df["normalized_time_score"] = 1 - ((df["avg_time"] - min_time) / time_range)
    
    # 计算新的综合评分
    df["new_composite_score"] = (
        0.6 * df["avg_top1_score"] + 
        0.4 * df["avg_top3_score"] + 
        0.1 * df["normalized_time_score"]  # 时间只占10%的权重
    )
    
    # 按新评分排序
    df_sorted = df.sort_values("new_composite_score", ascending=False)
    
    print("\n重新评估结果 (更注重准确性):")
    print(df_sorted.head(10).to_string())
    
    # 保存重新评估结果
    df_sorted.to_csv("reevaluated_results.csv", index=False, encoding="utf-8")
    
    # 分析最佳策略
    best_strategy = df_sorted.iloc[0]
    print(f"\n推荐的最佳策略: {best_strategy['strategy']}")
    print(f"新的综合评分: {best_strategy['new_composite_score']:.4f}")
    print(f"Top1分数: {best_strategy['avg_top1_score']:.4f}")
    print(f"Top3平均分数: {best_strategy['avg_top3_score']:.4f}")
    print(f"平均时间: {best_strategy['avg_time']:.4f}秒")
    
    return best_strategy['strategy']

if __name__ == "__main__":
    best_strategy = reevaluate_with_better_scoring()