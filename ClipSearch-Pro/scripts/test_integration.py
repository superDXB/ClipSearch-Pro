# scripts/test_integration.py
#!/usr/bin/env python3
"""
查询处理器集成测试
"""
import sys
from pathlib import Path

# 添加项目根目录到Python路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.clip_chinese import search_mix
from core.query_processor import QueryProcessor

def test_integration():
    """测试查询处理器与主系统的集成"""
    print("=== 查询处理器集成测试 ===")
    
    # 测试用例
    test_cases = [
        {"query": "红色连衣裙", "image": None},
        {"query": "蓝色牛仔裤", "image": "test_image.jpg"},
        {"query": "时尚外套", "image": "test_image.jpg"},
        {"query": "", "image": "test_image.jpg"},
    ]
    
    processor = QueryProcessor()
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n--- 测试用例 {i} ---")
        print(f"查询文本: '{test_case['query']}'")
        print(f"图像路径: {test_case['image']}")
        
        # 使用查询处理器处理
        processed = processor.process_query(test_case['query'], test_case['image'])
        print(f"优化后的参数: {processed['params']}")
        print(f"选择的融合方法: {processed['fusion_method']}")
        
        # 注意：这里不会实际执行搜索，只是验证参数处理
        print("✓ 参数处理成功")
    
    print("\n=== 集成测试完成 ===")

if __name__ == '__main__':
    test_integration()