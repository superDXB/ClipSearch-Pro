# phase3_hybrid_fusion_test.py
#!/usr/bin/env python3
"""
第三阶段：混合融合策略测试
基于前两个阶段的结果，测试混合融合策略
"""
import json
import itertools
from pathlib import Path
from phase1_basic_fusion_screening import run_search, TEST_CASES

def hybrid_fusion(query, image, method1, method2, ratio=0.5):
    """混合融合策略"""
    # 执行两种方法的搜索
    result1 = run_search(query, image, 0.5, 0.5, method1)
    result2 = run_search(query, image, 0.5, 0.5, method2)
    
    if not result1["success"] or not result2["success"]:
        return result1 if result1["success"] else result2
    
    # 合并结果
    combined_results = []
    
    # 为每个结果添加方法标记
    for score, path in result1["results"]:
        combined_results.append((score * ratio, path, method1))
    
    for score, path in result2["results"]:
        combined_results.append((score * (1 - ratio), path, method2))
    
    # 按路径分组并合并分数
    path_scores = {}
    for score, path, method in combined_results:
        if path not in path_scores:
            path_scores[path] = 0
        path_scores[path] += score
    
    # 转换为列表并排序
    final_results = [(score, path) for path, score in path_scores.items()]
    final_results.sort(key=lambda x: x[0], reverse=True)
    
    return {
        "success": True,
        "results": final_results,
        "time": result1["time"] + result2["time"],
        "error": None
    }

def main():
    """主测试函数"""
    # 加载第一阶段筛选出的方法
    with open("phase1_top_methods.json", "r", encoding="utf-8") as f:
        top_methods = json.load(f)
    
    print("=== 第三阶段：混合融合策略测试 ===")
    print(f"基础方法: {', '.join(top_methods)}")
    
    # 生成所有方法对
    method_pairs = list(itertools.combinations(top_methods, 2))
    print(f"方法对: {len(method_pairs)}个")
    
    all_results = {}
    
    for test_case in TEST_CASES:
        case_id = test_case["id"]
        query = test_case["query"]
        image = test_case["image"]
        description = test_case["description"]
        
        print(f"\n=== 测试用例 {case_id}: {description} ===")
        
        case_results = {}
        
        for method1, method2 in method_pairs:
            pair_name = f"{method1}+{method2}"
            print(f"  方法对: {pair_name}")
            
            # 测试不同的混合比例
            for ratio in [0.3, 0.5, 0.7]:
                print(f"    比例: {method1}={ratio}, {method2}={1-ratio}")
                
                result = hybrid_fusion(query, image, method1, method2, ratio)
                case_results[f"{pair_name}_ratio={ratio}"] = result
                
                # 打印前3个结果
                if result["success"]:
                    for j, (score, path) in enumerate(result["results"][:3]):
                        print(f"      {j+1}. {score:.4f} {Path(path).name}")
                else:
                    print(f"      错误: {result['error']}")
        
        all_results[case_id] = {
            "description": description,
            "query": query,
            "image": image,
            "results": case_results
        }
    
    # 保存结果
    with open("phase3_hybrid_fusion_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n=== 第三阶段测试完成 ===")
    print(f"结果保存到: phase3_hybrid_fusion_results.json")

if __name__ == "__main__":
    main()