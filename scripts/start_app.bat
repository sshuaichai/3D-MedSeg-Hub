@echo off
chcp 65001 >nul
setlocal

cd /d "%~dp0\.."
echo ============================================================
echo   3D MedSeg Hub v2.0 - 原生临床医学影像 3D 智能分割工作站
echo   隔离目录: %CD%
echo ============================================================
echo.

python -c "import PySide6, pydicom, psutil, skimage" 2>nul
if errorlevel 1 (
    echo [提示] 检测到当前 Python 环境缺少桌面端依赖，请先运行：
    echo        pip install -r app\requirements.txt
    echo.
    pause
    exit /b 1
)

start "" pythonw app\run_desktop.py
