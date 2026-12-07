@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Realtime Subtitle 1.0

rem Keep this launcher PURE ASCII: cmd.exe parses the batch byte stream with
rem the system code page (CP936 on Chinese Windows), so any UTF-8 Chinese here
rem would be mis-split into garbage commands. All Chinese UI lives in menu.py.
python --version >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Python not found. Install Python 3.11-3.14 and add it to PATH.
  echo         Download: https://www.python.org/downloads/
  pause
  exit /b 1
)

python menu.py %*
if errorlevel 1 (
  echo.
  echo [ERROR] Launcher exited with an error. See messages above.
  pause
)
exit /b 0
