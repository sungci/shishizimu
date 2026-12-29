@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
title Realtime Subtitle 3.2.0 - Command Line
python -B menu.py %*
exit /b %errorlevel%
