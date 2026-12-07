@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Realtime Subtitle 1.0 - Setup

rem PURE ASCII on purpose - see the main launcher bat for the rationale.
echo ============================================
echo  Realtime Subtitle 1.0 - Environment Setup
echo  Detect hardware - install deps - get model - check tools
echo ============================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Python not found. Install Python 3.11-3.14 and add it to PATH.
  echo         Download: https://www.python.org/downloads/
  pause
  exit /b 1
)

python bootstrap.py %*
if errorlevel 1 (
  echo.
  echo [ERROR] Setup failed. See messages above.
  pause
  exit /b 1
)

echo.
echo ============================================
echo  Setup complete. Run the main launcher and choose [2] to start.
echo ============================================
pause
exit /b 0
