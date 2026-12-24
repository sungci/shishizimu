@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
title Realtime Subtitle 2.1.0 - Setup
python -B desktop_app.py --install-dir . --setup %*
exit /b %errorlevel%
