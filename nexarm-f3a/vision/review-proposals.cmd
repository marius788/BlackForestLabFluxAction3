@echo off
setlocal
cd /d "%~dp0.."
set "PY=plugin\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=..\..\..\nexarm-f3a\plugin\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Projekt-Python fehlt.
  exit /b 1
)
"%PY%" -m vision.annotate outputs/real02/nexarm_queenskiss_v1 --split train --first-per-episode --weights outputs/adapted.pt
if errorlevel 1 pause
