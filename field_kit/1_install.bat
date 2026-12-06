@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set PY=
where py >nul 2>nul && set PY=py -3
if not defined PY where python >nul 2>nul && set PY=python
if not defined PY (
  echo.
  echo [STOP] Python is not installed on this PC.
  echo        Ask IT to install Python 3.10 or newer, then run this file again.
  pause
  exit /b 1
)
%PY% --version
if exist "field_kit\wheels" (
  echo Installing from the offline package folder field_kit\wheels ...
  %PY% -m pip install --no-index --find-links field_kit\wheels -e .
) else (
  %PY% -m pip install -e .
)
if errorlevel 1 (
  echo.
  echo [STOP] Install failed. Send the messages above to Claude.
  pause
  exit /b 1
)
echo.
echo [OK] Install finished. Next: double-click 2_practice.bat
pause
