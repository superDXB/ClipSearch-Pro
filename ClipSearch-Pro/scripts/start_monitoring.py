#!/usr/bin/env python3
"""
启动和管理监控系统
"""
import argparse
import time
import logging
import sys
import os
from pathlib import Path
import threading
from datetime import datetime

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/monitoring.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("monitoring")

def start_monitoring_system(host='127.0.0.1', port=8050, debug=False):
    """启动完整的监控系统"""
    try:
        # 导入监控组件
        from core.monitoring.collector import MetricsCollector
        from core.monitoring.analyzer import PerformanceAnalyzer
        from core.monitoring.dashboard import create_dashboard
        
        logger.info("初始化监控组件...")
        
        # 创建监控组件实例
        collector = MetricsCollector()
        analyzer = PerformanceAnalyzer(collector)
        
        # 启动数据收集
        logger.info("启动数据收集器...")
        collector.start_collection()
        
        # 创建仪表板应用
        logger.info("创建监控仪表板...")
        app = create_dashboard(collector, analyzer)
        
        # 在单独线程中启动仪表板
        def run_dashboard():
            try:
                logger.info(f"启动监控仪表板: http://{host}:{port}")
                
                # 尝试不同的启动方式
                try:
                    # 新版本Dash
                    app.run(host=host, port=port, debug=debug)
                except AttributeError:
                    # 旧版本Dash
                    app.run_server(host=host, port=port, debug=debug)
                    
            except Exception as e:
                logger.error(f"仪表板启动失败: {e}")
        
        dashboard_thread = threading.Thread(target=run_dashboard, daemon=True)
        dashboard_thread.start()
        
        # 返回监控组件实例
        return {
            'collector': collector,
            'analyzer': analyzer,
            'app': app,
            'dashboard_thread': dashboard_thread
        }
        
    except ImportError as e:
        logger.error(f"导入监控组件失败: {e}")
        logger.error("请确保已正确安装所有依赖: pip install dash plotly psutil gputil")
        return None
    except Exception as e:
        logger.error(f"启动监控系统失败: {e}")
        return None

def stop_monitoring_system(monitoring_components):
    """停止监控系统"""
    if monitoring_components and 'collector' in monitoring_components:
        monitoring_components['collector'].stop_collection()
        logger.info("监控系统已停止")

def main():
    """主函数，处理命令行参数"""
    parser = argparse.ArgumentParser(description='启动ClipSearch-Pro监控系统')
    parser.add_argument('--host', default='127.0.0.1', help='监控仪表板主机地址')
    parser.add_argument('--port', type=int, default=8050, help='监控仪表板端口')
    parser.add_argument('--debug', action='store_true', help='启用调试模式')
    parser.add_argument('--duration', type=int, default=0, 
                       help='运行时长(分钟)，0表示无限运行')
    
    args = parser.parse_args()
    
    # 确保日志目录存在
    Path("logs").mkdir(exist_ok=True)
    
    logger.info("=" * 50)
    logger.info("启动ClipSearch-Pro监控系统")
    logger.info(f"时间: {datetime.now()}")
    logger.info("=" * 50)
    
    # 启动监控系统
    monitoring_components = start_monitoring_system(args.host, args.port, args.debug)
    
    if not monitoring_components:
        logger.error("监控系统启动失败")
        return
    
    # 生成测试数据
    try:
        monitoring_components['collector'].generate_test_data(10)
        logger.info("已生成测试数据，刷新仪表板查看")
    except Exception as e:
        logger.error(f"生成测试数据失败: {e}")
    
    try:
        # 根据运行时长决定是否等待
        if args.duration > 0:
            logger.info(f"监控系统将运行 {args.duration} 分钟")
            time.sleep(args.duration * 60)
        else:
            logger.info("监控系统已启动，按 Ctrl+C 停止")
            # 无限等待，直到收到中断信号
            while True:
                time.sleep(1)
                
    except KeyboardInterrupt:
        logger.info("收到中断信号，正在停止监控系统...")
    except Exception as e:
        logger.error(f"监控系统运行错误: {e}")
    finally:
        stop_monitoring_system(monitoring_components)
        logger.info("监控系统已完全停止")
                

if __name__ == '__main__':
    main()