@echo off
chcp 65001 > nul
cd /d d:\大三下文件汇总\图机器学习\RAG
echo 正在启动 GraphRAG 问答系统...
echo 启动后请在浏览器访问: http://localhost:8501
echo.
venv\Scripts\streamlit.exe run main.py --server.port 8501 --server.headless false
pause
