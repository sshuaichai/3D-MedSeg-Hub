@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "LAUNCH_MODE=%~1"
if "%LAUNCH_MODE%"=="" set "LAUNCH_MODE=--exe"

if /I "%LAUNCH_MODE%"=="--source" (
    echo [3D MedSeg Hub] 以源码开发模式启动...
    start "" pythonw app\run_desktop.py
    exit /b 0
)

if /I "%LAUNCH_MODE%"=="--docker" (
    echo ============================================================
    echo   3D MedSeg Hub - Docker 隔离容器一键启动检查
    echo ============================================================
    where docker >nul 2>nul
    if errorlevel 1 (
        echo [提示] 未检测到 Docker CLI。请先安装 Docker Desktop for Windows（启用 WSL2 后端）。
        echo        客户端仍可打开阅片/查看历史/导入导出，但 AI 分割推理需要 Docker 运行。
        echo.
    ) else (
        docker info >nul 2>nul
        if errorlevel 1 (
            echo [提示] Docker Daemon 尚未运行，请先启动 Docker Desktop 并等待状态为 Running。
            echo.
        ) else (
            echo [OK] Docker Daemon 已就绪。
        )
    )
)

if exist "%~dp03D_MedSeg_Hub.exe" (
    start "" "%~dp03D_MedSeg_Hub.exe" --mode docker
    exit /b 0
)

if exist "%~dp0dist\3D_MedSeg_Hub\3D_MedSeg_Hub.exe" (
    start "" "%~dp0dist\3D_MedSeg_Hub\3D_MedSeg_Hub.exe" --mode docker
    exit /b 0
)

echo [提示] 未找到独立 3D_MedSeg_Hub.exe，回退至 Python 源码启动客户端（推理仍默认使用 Docker）。
start "" pythonw app\run_desktop.py
