@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
"%PY%" -u run.py
if errorlevel 1 exit /b 1
"%PY%" -u receiver_audit.py
if errorlevel 1 exit /b 1
"%PY%" -u progressive.py
if errorlevel 1 exit /b 1
"%PY%" -u make_figures.py
if errorlevel 1 exit /b 1
"%PY%" -u prefix_consistency.py
if errorlevel 1 exit /b 1
echo Reproduction completed.
