# tests/accuracy_test.py
#!/usr/bin/env python3
"""
准确率测试脚本
测试多策略系统在不同查询类型上的准确率
"""
import subprocess
import time
import json
from pathlib import Path

def run_search_test(query_type, query, image=None, fusion_method="auto", topk=5):
    """运行搜索测试"""
    cmd = ["python", "main.py", "search_mix"]
    
    if query:
        cmd.extend(["--query", query])
    if image:
        cmd.extend(["--image", image])
    
    cmd.extend(["--fusion_method", fusion_method])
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
    except Exception as e:
        return {
            "success": False,
            "results": [],
            "time": 0,
            "error": str(e)
        }

def test_accuracy():
    """测试多策略系统的准确率"""
    test_cases = [
        # 纯文本查询
        {"type": "text_only", "query": "狗", "image": None, "description": "纯文本查询：狗"},
        {"type": "text_only", "query": "猫", "image": None, "description": "纯文本查询：猫"},
        {"type": "text_only", "query": "海边", "image": None, "description": "纯文本查询：海边"},
        
        # 纯图像查询
        {"type": "image_only", "query": None, "image": "data/images/000001.jpg", "description": "纯图像查询：雪地柯基"},
        {"type": "image_only", "query": None, "image": "data/images/000003.jpg", "description": "纯图像查询：边境牧羊犬"},
        {"type": "image_only", "query": None, "image": "data/images/000005.jpg", "description": "纯图像查询：海边小狗"},
        
        # 混合查询
        {"type": "mixed", "query": "狗", "image": "data/images/000001.jpg", "description": "混合查询：狗 + 雪地柯基"},
        {"type": "mixed", "query": "海边", "image": "data/images/000005.jpg", "description": "混合查询：海边 + 海边小狗"},
        {"type": "mixed", "query": "猫", "image": "data/images/000002.jpg", "description": "混合查询：猫 + 猫咪图片"},
    ]
    
    results = {}
    
    print("开始准确率测试...")
    
    for i, test_case in enumerate(test_cases):
        query_type = test_case["type"]
        query = test_case["query"]
        image = test_case["image"]
        description = test_case["description"]
        
        print(f"\n测试用例 {i+1}: {description}")
        
        # 使用多策略系统（auto模式）
        result = run_search_test(query_type, query, image, "auto")
        
        if result["success"]:
            # 提取前3个结果的分数
            top_scores = [score for score, _ in result["results"][:3]]
            avg_score = sum(top_scores) / len(top_scores) if top_scores else 0
            
            results[f"case_{i+1}"] = {
                "type": query_type,
                "description": description,
                "top1_score": top_scores[0] if top_scores else 0,
                "top3_avg_score": avg_score,
                "time": result["time"],
                "success": True
            }
            
            print(f"  Top1分数: {top_scores[0] if top_scores else 0:.4f}")
            print(f"  Top3平均分数: {avg_score:.4f}")
            print(f"  响应时间: {result['time']:.2f}s")
            
            # 打印前3个结果
            for j, (score, path) in enumerate(result["results"][:3]):
                print(f"    {j+1}. {score:.4f} {Path(path).name}")
        else:
            results[f"case_{i+1}"] = {
                "type": query_type,
                "description": description,
                "error": result["error"],
                "success": False
            }
            print(f"  错误: {result['error']}")
    
    # 计算不同类型查询的平均分数
    type_stats = {}
    for case_id, case_data in results.items():
        if case_data["success"]:
            query_type = case_data["type"]
            if query_type not in type_stats:
                type_stats[query_type] = {
                    "count": 0,
                    "total_top1": 0,
                    "total_top3": 0,
                    "total_time": 0
                }
            
            type_stats[query_type]["count"] += 1
            type_stats[query_type]["total_top1"] += case_data["top1_score"]
            type_stats[query_type]["total_top3"] += case_data["top3_avg_score"]
            type_stats[query_type]["total_time"] += case_data["time"]
    
    # 计算平均值
    for query_type, stats in type_stats.items():
        stats["avg_top1"] = stats["total_top1"] / stats["count"]
        stats["avg_top3"] = stats["total_top3"] / stats["count"]
        stats["avg_time"] = stats["total_time"] / stats["count"]
    
    # 保存结果
    with open("accuracy_test_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "detailed_results": results,
            "type_statistics": type_stats
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\n测试完成! 结果保存到 accuracy_test_results.json")
    
    # 打印统计信息
    print("\n=== 统计信息 ===")
    for query_type, stats in type_stats.items():
        print(f"{query_type}:")
        print(f"  平均Top1分数: {stats['avg_top1']:.4f}")
        print(f"  平均Top3分数: {stats['avg_top3']:.4f}")
        print(f"  平均响应时间: {stats['avg_time']:.2f}s")
    
    return results, type_stats

if __name__ == "__main__":
    test_accuracy()