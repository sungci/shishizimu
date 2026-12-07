@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo  Hy MT3 Translation Engine (llama.cpp)
echo  Thin wrapper -^> start.py --only-mt
echo ============================================

python start.py --only-mt %*
pause
