@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Realtime Subtitle 1.0 - Service

rem PURE ASCII on purpose - see the main launcher bat for the rationale.
echo ============================================
echo  Realtime Subtitle 1.0 - Start Service
echo  After "=== READY ===" open:
echo  http://localhost:8000/subtitle
echo  Press Ctrl + C to stop all services
echo ============================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Python not found. Run the setup launcher first.
  pause
  exit /b 1
)

python -c "import whisperlivekit, fastapi, uvicorn, httpx" >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Core dependencies missing. Run the setup launcher first.
  pause
  exit /b 1
)

python start.py %*
pause
exit /b 0
