@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo  Hy MT3 Subtitle Server
echo  Thin wrapper -^> start.py --no-mt
echo ============================================

python start.py --no-mt %*
pause
