@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set TARGET=%~1
if "%TARGET%"=="" set TARGET=%~dp0my_data
cd /d "%~dp0.."
set PY=python
where py >nul 2>nul && set PY=py -3
%PY% -m apm_point.fieldkit "%TARGET%"
echo.
if exist "%TARGET%\result" start "" "%TARGET%\result"
pause
