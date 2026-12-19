@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
"plugin\.venv\Scripts\python.exe" -m tools.replay_qk_vision %*
if errorlevel 1 pause
