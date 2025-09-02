# phase2_advanced_fusion_test.py
#!/usr/bin/env python3
"""
第二阶段：高级融合策略测试
基于第一阶段筛选出的方法，测试更高级的融合策略
"""
import json
import subprocess
import time
from pathlib import Path
from phase1_basic_fusion_screening import TEST_CASES

# 高级融合策略
ADVANCED_STRATEGIES = [
    "adaptive_weighted",  # 基于查询内容自适应调整权重
    "hierarchical_fusion",  # 分层融合
    "attention_based"  # 基于注意力的融合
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

def adaptive_weighted_fusion(query, image, base_method):
    """自适应权重融合策略"""
    # 基于查询内容动态调整权重
    if query and len(query) > 10:  # 长文本查询
        return base_method, 0.7, 0.3
    elif image and not query:  # 纯图像查询
        return base_method, 0.2, 0.8
    else:  # 短文本或混合查询
        return base_method, 0.5, 0.5

def hierarchical_fusion(query, image, base_method):
    """分层融合策略"""
    # 先分别搜索文本和图像，然后融合结果
    # 这里简化实现，实际应该分别执行搜索然后融合结果
    return base_method, 0.5, 0.5

def attention_based_fusion(query, image, base_method):
    """基于注意力的融合策略"""
    # 处理None值的情况
    query_text = query or ""
    
    # 模拟注意力机制，根据查询内容调整融合方式
    if "狗" in query_text or "猫" in query_text:
        return base_method, 0.6, 0.4  # 对动物查询更注重文本
    elif "海边" in query_text or "天空" in query_text:
        return base_method, 0.4, 0.6  # 对场景查询更注重图像
    else:
        return base_method, 0.5, 0.5

def run_advanced_search(query, image, strategy, base_method):
    """执行高级策略搜索"""
    if strategy == "adaptive_weighted":
        method, w_text, w_img = adaptive_weighted_fusion(query, image, base_method)
    elif strategy == "hierarchical_fusion":
        method, w_text, w_img = hierarchical_fusion(query, image, base_method)
    elif strategy == "attention_based":
        method, w_text, w_img = attention_based_fusion(query, image, base_method)
    else:
        method, w_text, w_img = base_method, 0.5, 0.5
    
    return run_search(query, image, w_text, w_img, method)

def main():
    """主测试函数"""
    # 加载第一阶段筛选出的方法
    with open("phase1_top_methods.json", "r", encoding="utf-8") as f:
        top_methods = json.load(f)
    
    print("=== 第二阶段：高级融合策略测试 ===")
    print(f"基础方法: {', '.join(top_methods)}")
    print(f"高级策略: {', '.join(ADVANCED_STRATEGIES)}")
    
    all_results = {}
    
    for test_case in TEST_CASES:
        case_id = test_case["id"]
        query = test_case["query"]
        image = test_case["image"]
        description = test_case["description"]
        
        print(f"\n=== 测试用例 {case_id}: {description} ===")
        
        case_results = {}
        
        for base_method in top_methods:
            print(f"  基础方法: {base_method}")
            method_results = {}
            
            for strategy in ADVANCED_STRATEGIES:
                print(f"    策略: {strategy}")
                
                result = run_advanced_search(query, image, strategy, base_method)
                method_results[strategy] = result
                
                # 打印前3个结果
                if result["success"]:
                    for j, (score, path) in enumerate(result["results"][:3]):
                        print(f"      {j+1}. {score:.4f} {Path(path).name}")
                else:
                    print(f"      错误: {result['error']}")
            
            case_results[base_method] = method_results
        
        all_results[case_id] = {
            "description": description,
            "query": query,
            "image": image,
            "results": case_results
        }
    
    # 保存结果
    with open("phase2_advanced_fusion_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n=== 第二阶段测试完成 ===")
    print(f"结果保存到: phase2_advanced_fusion_results.json")

if __name__ == "__main__":
    main()