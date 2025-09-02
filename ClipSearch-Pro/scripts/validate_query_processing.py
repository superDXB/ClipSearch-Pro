# scripts/validate_query_processing.py
#!/usr/bin/env python3
"""
查询处理功能交互式验证脚本
"""
import sys
from pathlib import Path

# 添加项目根目录到Python路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.query_processor import QueryProcessor

def interactive_test():
    """交互式测试查询处理功能"""
    processor = QueryProcessor()
    
    print("=== 查询处理功能验证 ===")
    print("输入 'quit' 退出")
    print()
    
    while True:
        query_text = input("请输入查询文本 (或输入 'quit' 退出): ")
        if query_text.lower() == 'quit':
            break
            
        # 模拟图像路径（实际使用时可以替换为真实路径）
        image_path = "test_image.jpg" if input("是否有图像? (y/n): ").lower() == 'y' else None
        
        # 处理查询
        result = processor.process_query(query_text, image_path)
        
        # 显示结果
        print("\n=== 查询分析结果 ===")
        print(f"查询类型: {result['analysis'].query_type}")
        print(f"文本复杂度: {result['analysis'].text_complexity}")
        print(f"视觉重要性: {result['analysis'].visual_importance}")
        print(f"提取的实体: {result['analysis'].entities}")
        print(f"扩展后的查询: {result['analysis'].expanded_query}")
        
        print("\n=== 优化后的参数 ===")
        print(f"文本权重: {result['params']['text_weight']}")
        print(f"图像权重: {result['params']['image_weight']}")
        print(f"返回结果数量: {result['params']['top_k']}")
        print(f"是否重排序: {result['params']['rerank']}")
        print(f"相似度阈值: {result['params']['similarity_threshold']}")
        print(f"选择的融合方法: {result['fusion_method']}")
        
        print("\n" + "="*50 + "\n")

if __name__ == '__main__':
    interactive_test()