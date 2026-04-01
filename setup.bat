@echo off
chcp 65001 > nul
echo =============================================
echo    GraphRAG · 红楼梦智能问答 — 环境搭建
echo =============================================
echo.

echo [1/4] 正在创建 Python 虚拟环境...
python -m venv venv
if errorlevel 1 (
    echo    [错误] 虚拟环境创建失败！请确认 Python 已正确安装。
    pause
    exit /b 1
)
echo    [成功] 虚拟环境已创建。
echo.

echo [2/4] 升级 pip...
venv\Scripts\pip.exe install -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade pip
echo.

echo [3/4] 安装依赖项（使用清华镜像源）...
venv\Scripts\pip.exe install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
if errorlevel 1 (
    echo    [错误] 依赖安装失败！请检查网络连接或清华镜像源是否可用。
    pause
    exit /b 1
)
echo    [成功] 依赖安装完毕。
echo.

echo [4/4] 安装完成！
echo.
echo =============================================
echo    后续步骤：
echo =============================================
echo.
echo 【启动应用】
echo    venv\Scripts\streamlit.exe run main.py
echo.
echo 【（可选）构建知识图谱 — 需要 Neo4j 已运行】
echo    venv\Scripts\python.exe kg_builder.py ^
echo        --api_key sk-xxx ^
echo        --neo4j_password 你的密码 ^
echo        --max_chunks 50
echo.
echo 【Neo4j 下载地址】
echo    https://neo4j.com/download/
echo    社区版免费，启动后默认端口 bolt://localhost:7687
echo.
pause
