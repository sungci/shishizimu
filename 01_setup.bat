@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo  Hy MT3 Subtitle - Environment Setup
echo  Thin wrapper -^> bootstrap.py (cross-platform)
echo ============================================
echo.

python bootstrap.py %*
if errorlevel 1 (
    echo.
    echo [ERROR] Setup failed. See messages above.
    pause
    exit /b 1
)

echo.
echo Setup complete. Next: python start.py
pause
