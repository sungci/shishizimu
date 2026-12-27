@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
title Realtime Subtitle 3.1.0
rem Match the offline folder and its same-named executable, including Unicode names.
for /d %%D in ("dist\*3.1.0") do if exist "%%~fD\portable.json" if exist "%%~fD\%%~nxD.exe" (
  "%%~fD\%%~nxD.exe" %*
  exit /b
)
rem A source checkout must never follow a different installed copy.
python -B desktop_app.py --install-dir . %*
exit /b %errorlevel%
