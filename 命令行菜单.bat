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

"%PY%" -u start.py
set "ERR=%ERRORLEVEL%"
echo.
if not "%ERR%"=="0" echo Program exited with code %ERR%.
echo Press any key to close...
pause >nul
exit /b %ERR%
