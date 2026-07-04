@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

if exist "%~dp0tools\ffmpeg\bin\ffmpeg.exe" (
    set "PATH=%~dp0tools\ffmpeg\bin;%PATH%"
)

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Python venv not found. Please run install first.
    echo.
    echo Press any key to close...
    pause >nul
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Invoke-WebRequest -Uri 'http://127.0.0.1:7860' -UseBasicParsing -TimeoutSec 2 | Out-Null; Start-Process 'http://127.0.0.1:7860'; exit 0 } catch { exit 1 }" >nul 2>nul
if "%ERRORLEVEL%"=="0" exit /b 0

"%PY%" -u web_app.py
set "ERR=%ERRORLEVEL%"
echo.
if not "%ERR%"=="0" echo Program exited with code %ERR%.
echo Press any key to close...
pause >nul
exit /b %ERR%
