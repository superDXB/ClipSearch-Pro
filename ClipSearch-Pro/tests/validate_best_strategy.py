# validate_best_strategy.py
#!/usr/bin/env python3
"""
验证最佳策略的实际效果
"""
import subprocess
import time
import pandas as pd
import json
from pathlib import Path

def test_strategy(strategy_name, test_cases):
    """测试特定策略在实际查询中的表现"""
    results = {}
    
    for case_id, test_case in test_cases.items():
        query = test_case["query"]
        image = test_case["image"]
        description = test_case["description"]
        
        print(f"\n测试用例 {case_id}: {description}")
        print(f"策略: {strategy_name}")
        
        # 构建命令
        cmd = ["python", "clip_chinese.py", "search_mix"]
        
        if query:
            cmd.extend(["--query", query])
        if image:
            cmd.extend(["--image", image])
        
        # 解析策略名称以获取参数
        if strategy_name.startswith("basic_"):
            method = strategy_name.replace("basic_", "")
            w_text, w_img = 0.5, 0.5
        elif strategy_name.startswith("advanced_"):
            parts = strategy_name.split("_")
            method = parts[1]  # 基础方法
            strategy = parts[2]  # 高级策略
            # 这里需要根据策略确定权重
            w_text, w_img = 0.5, 0.5
        elif strategy_name.startswith("hybrid_"):
            # 处理混合策略
            parts = strategy_name.split("_")
            method1 = parts[1]
            method2 = parts[2].split("+")[0]
            ratio = float(parts[3].split("=")[1])
            # 简化处理，使用第一个方法
            method = method1
            w_text, w_img = 0.5, 0.5
        else:
            method = strategy_name
            w_text, w_img = 0.5, 0.5
        
        cmd.extend(["--w_text", str(w_text)])
        cmd.extend(["--w_img", str(w_img)])
        cmd.extend(["--fusion_method", method])
        cmd.extend(["--topk", "5"])
        
        # 执行搜索
        start_time = time.time()
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            elapsed_time = time.time() - start_time
            
            # 解析结果
            search_results = []
            for line in result.stdout.strip().split('\n'):
                if line and ' ' in line:
                    try:
                        score, path = line.split(' ', 1)
                        search_results.append((float(score), path.strip()))
                    except:
                        continue
            
            results[case_id] = {
                "success": True,
                "results": search_results,
                "time": elapsed_time
            }
            
            # 打印结果
            print("前5个结果:")
            for i, (score, path) in enumerate(search_results[:5]):
                print(f"  {i+1}. {score:.4f} {Path(path).name}")
            
        except Exception as e:
            results[case_id] = {
                "success": False,
                "error": str(e),
                "time": 0
            }
            print(f"错误: {e}")
    
    return results

def main():
    # 定义一些测试用例
    test_cases = {
        "T1": {"query": "狗", "image": None, "description": "纯文本查询：狗"},
        "I1": {"query": None, "image": "data/images/000001.jpg", "description": "纯图像查询：雪地柯基"},
        "M1": {"query": "狗", "image": "data/images/000001.jpg", "description": "混合查询：狗 + 雪地柯基"},
    }
    
    # 加载重新评估结果
    try:
        df = pd.read_csv("reevaluated_results.csv")
        best_strategy = df.iloc[0]["strategy"]
        print(f"测试最佳策略: {best_strategy}")
        
        # 测试最佳策略
        results = test_strategy(best_strategy, test_cases)
        
        # 保存测试结果
        with open("best_strategy_validation.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
            
        print(f"\n验证完成! 结果保存到 best_strategy_validation.json")
        
    except FileNotFoundError:
        print("请先运行 reevaluate_results.py")

if __name__ == "__main__":
    main()