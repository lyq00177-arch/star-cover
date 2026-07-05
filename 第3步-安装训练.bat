@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo  star-cover 训练功能安装（可选，需要联网）
echo  会下载训练内核 Applio 并建独立环境，约 5-8GB、20-40 分钟
echo  装它不会影响已经能用的翻唱功能
echo  中途失败再双击一次本文件即可续装
echo ============================================
powershell -NoProfile -ExecutionPolicy Bypass -File "install_train_windows.ps1"
echo.
echo （按任意键关闭窗口）
pause >nul
