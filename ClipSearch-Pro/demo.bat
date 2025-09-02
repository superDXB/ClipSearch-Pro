@echo off
echo 启动ClipSearch-Pro演示系统...

REM 启动监控系统（新窗口）
start cmd /k "python scripts/start_monitoring.py"

REM 等待一会儿
timeout /t 3

REM 启动Gradio Web界面
echo 启动Web界面：http://127.0.0.1:7860
python utils/app.py