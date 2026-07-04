@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo  star-cover 自动安装（需要联网，约 10-30 分钟）
echo  如果中途失败，再双击一次本文件即可续装
echo ============================================
powershell -NoProfile -ExecutionPolicy Bypass -File "install_windows.ps1"
echo.
echo （按任意键关闭窗口）
pause >nul
