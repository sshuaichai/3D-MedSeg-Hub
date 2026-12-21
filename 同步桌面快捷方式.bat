@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ============================================================
echo   3D MedSeg Hub — 桌面快捷方式版本同步工具
echo ============================================================
echo   [1] 独立软件版 (.exe + Docker 隔离引擎)  [推荐]
echo   [2] Docker 一键全栈检查版 (预检 Docker Desktop)
echo   [3] 源码开发版 (Python 源码启动)
echo   [4] 移除桌面快捷方式
echo ============================================================
set /p CHOICE=请输入选项 (1-4): 

set "MODE=standalone_exe"
if "%CHOICE%"=="1" set "MODE=standalone_exe"
if "%CHOICE%"=="2" set "MODE=docker_fullstack"
if "%CHOICE%"=="3" set "MODE=source_dev"

if "%CHOICE%"=="4" (
    python scripts\sync_shortcut.py --remove
    pause
    exit /b 0
)

if exist "%~dp03D_MedSeg_Hub.exe" (
    "%~dp03D_MedSeg_Hub.exe" --sync-shortcut %MODE%
) else (
    python scripts\sync_shortcut.py --mode %MODE%
)
echo.
echo [完成] 桌面快捷方式已同步更新！
pause
