#!/usr/bin/env python3
"""
修复后的分析脚本，处理列名冲突
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_and_analyze():
    """加载和分析数据"""
    # 检查文件是否存在
    if not os.path.exists("systematic_test_analysis_reliable.csv"):
        print("错误: 未找到系统测试分析文件 systematic_test_analysis_reliable.csv")
        return None
    
    # 加载系统测试数据
    try:
        sys_df = pd.read_csv("systematic_test_analysis_reliable.csv")
        print(f"成功加载系统测试数据，共 {len(sys_df)} 行")
            
    except Exception as e:
        print(f"加载系统测试数据时出错: {e}")
        return None
    
    # 加载人工评估数据（如果有）
    if os.path.exists("manual_evaluation.csv"):
        try:
            eval_df = pd.read_csv("manual_evaluation.csv")
            print(f"成功加载人工评估数据，共 {len(eval_df)} 行")
            
            # 合并数据，处理列名冲突
            # 首先重命名人工评估数据中的 top1_score 列，避免冲突
            eval_df = eval_df.rename(columns={'top1_score': 'eval_top1_score'})
            
            # 合并数据
            merge_columns = ['case_id', 'method', 'weight']
            merged_df = pd.merge(sys_df, eval_df, on=merge_columns, how='left')
            return merged_df
        except Exception as e:
            print(f"加载或合并人工评估数据时出错: {e}")
            return sys_df
    else:
        print("未找到人工评估数据，仅分析系统测试数据")
        return sys_df

def create_visualizations(df):
    """创建可视化图表"""
    if df is None:
        return
    
    # 1. 不同方法的平均得分比较
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    method_scores = df.groupby("method")["top1_score"].mean().sort_values(ascending=False)
    method_scores.plot(kind="bar", color="skyblue")
    plt.title("不同融合方法的平均Top1得分")
    plt.ylabel("平均Top1得分")
    plt.xticks(rotation=45)
    
    plt.subplot(1, 2, 2)
    if "relevance_score" in df.columns:
        method_rel_scores = df.groupby("method")["relevance_score"].mean().sort_values(ascending=False)
        method_rel_scores.plot(kind="bar", color="lightcoral")
        plt.title("不同融合方法的平均人工评分")
        plt.ylabel("平均人工评分")
        plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig("method_comparison.png", dpi=300, bbox_inches="tight")
    print("生成方法比较图表: method_comparison.png")
    
    # 2. 不同查询类型的性能比较
    if "query_type" in df.columns:
        plt.figure(figsize=(10, 6))
        query_type_scores = df.groupby("query_type")["top1_score"].mean()
        query_type_scores.plot(kind="bar", color=["lightblue", "lightgreen", "lightcoral"])
        plt.title("不同查询类型的平均Top1得分")
        plt.ylabel("平均Top1得分")
        plt.savefig("query_type_comparison.png", dpi=300, bbox_inches="tight")
        print("生成查询类型比较图表: query_type_comparison.png")
    
    # 3. 响应时间分析
    plt.figure(figsize=(10, 6))
    time_by_method = df.groupby("method")["response_time"].mean().sort_values(ascending=False)
    time_by_method.plot(kind="bar", color="orange")
    plt.title("不同融合方法的平均响应时间")
    plt.ylabel("响应时间（秒）")
    plt.xticks(rotation=45)
    plt.savefig("response_time.png", dpi=300, bbox_inches="tight")
    print("生成响应时间图表: response_time.png")
    
    # 4. 权重效果分析（仅限混合查询）
    if "weight" in df.columns and "query_type" in df.columns:
        mixed_df = df[df["query_type"] == "混合"]
        if not mixed_df.empty:
            plt.figure(figsize=(10, 6))
            weight_scores = mixed_df.groupby("weight")["top1_score"].mean()
            weight_scores.plot(kind="bar", color="purple")
            plt.title("不同权重组合在混合查询中的平均Top1得分")
            plt.ylabel("平均Top1得分")
            plt.xticks(rotation=45)
            plt.savefig("weight_analysis.png", dpi=300, bbox_inches="tight")
            print("生成权重分析图表: weight_analysis.png")

def generate_report(df):
    """生成文本报告"""
    if df is None:
        return
    
    report_lines = ["# ClipSearch-Pro 融合策略测试报告", ""]
    
    # 总体统计
    report_lines.append("## 总体统计")
    report_lines.append(f"- 总测试用例数: {df['case_id'].nunique()}")
    report_lines.append(f"- 测试配置组合数: {len(df)}")
    report_lines.append(f"- 平均Top1得分: {df['top1_score'].mean():.4f}")
    report_lines.append(f"- 平均响应时间: {df['response_time'].mean():.2f}秒")
    
    if "relevance_score" in df.columns:
        report_lines.append(f"- 平均人工评分: {df['relevance_score'].mean():.2f}/5.0")
    
    report_lines.append("")
    
    # 最佳方法排名
    report_lines.append("## 融合方法排名 (按Top1得分)")
    method_ranking = df.groupby("method")["top1_score"].mean().sort_values(ascending=False)
    for i, (method, score) in enumerate(method_ranking.items(), 1):
        report_lines.append(f"{i}. {method}: {score:.4f}")
    
    report_lines.append("")
    
    # 最佳权重组合（仅混合查询）
    if "weight" in df.columns and "query_type" in df.columns:
        mixed_df = df[df["query_type"] == "混合"]
        if not mixed_df.empty:
            report_lines.append("## 权重组合排名 (混合查询，按Top1得分)")
            weight_ranking = mixed_df.groupby("weight")["top1_score"].mean().sort_values(ascending=False)
            for i, (weight, score) in enumerate(weight_ranking.items(), 1):
                report_lines.append(f"{i}. {weight}: {score:.4f}")
    
    report_lines.append("")
    
    # 响应时间排名
    report_lines.append("## 响应时间排名 (从快到慢)")
    time_ranking = df.groupby("method")["response_time"].mean().sort_values()
    for i, (method, time_val) in enumerate(time_ranking.items(), 1):
        report_lines.append(f"{i}. {method}: {time_val:.2f}秒")
    
    # 保存报告
    with open("test_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    
    print("测试报告已生成: test_report.md")

def main():
    """主函数"""
    print("开始分析测试结果...")
    
    df = load_and_analyze()
    if df is None:
        print("无法加载数据，分析终止")
        return
    
    print(f"\n数据分析摘要:")
    print(f"- 数据行数: {len(df)}")
    print(f"- 可用列: {list(df.columns)}")
    print(f"- Top1得分范围: {df['top1_score'].min():.4f} - {df['top1_score'].max():.4f}")
    
    create_visualizations(df)
    generate_report(df)
    
    # 显示最佳配置建议
    best_method = df.groupby("method")["top1_score"].mean().idxmax()
    best_score = df.groupby("method")["top1_score"].mean().max()
    
    print(f"\n=== 最佳配置建议 ===")
    print(f"推荐融合方法: {best_method} (平均Top1得分: {best_score:.4f})")
    
    # 如果有混合查询数据，推荐最佳权重
    if "weight" in df.columns and "query_type" in df.columns:
        mixed_df = df[df["query_type"] == "混合"]
        if not mixed_df.empty:
            best_weight = mixed_df.groupby("weight")["top1_score"].mean().idxmax()
            best_weight_score = mixed_df.groupby("weight")["top1_score"].mean().max()
            print(f"推荐权重组合: {best_weight} (平均Top1得分: {best_weight_score:.4f})")
    
    # 最快方法
    fastest_method = df.groupby("method")["response_time"].mean().idxmin()
    fastest_time = df.groupby("method")["response_time"].mean().min()
    print(f"最快方法: {fastest_method} (平均响应时间: {fastest_time:.2f}秒)")

if __name__ == "__main__":
    main()