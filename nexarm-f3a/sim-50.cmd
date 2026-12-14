@echo off
setlocal
cd /d "%~dp0"
title NexArm V2 - 50 synthetische Trainingsfolgen
set "PYTHONUTF8=1"
set "SVT_LOG=1"
uv run --offline --project plugin --with mujoco python -u cloud\sim_drive50.py %*
exit /b %ERRORLEVEL%
