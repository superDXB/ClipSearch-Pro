#!/usr/bin/env python3
"""
ClipSearch-Pro 主入口文件
"""
import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# 导入并运行核心模块
from core.clip_chinese import main

if __name__ == "__main__":
    main()