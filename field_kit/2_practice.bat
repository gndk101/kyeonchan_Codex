@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0.."
set PY=python
where py >nul 2>nul && set PY=py -3
%PY% field_kit\make_practice.py field_kit\practice
%PY% -m apm_point.fieldkit field_kit\practice
echo.
echo Result folder: field_kit\practice\result
start "" "field_kit\practice\result"
pause
