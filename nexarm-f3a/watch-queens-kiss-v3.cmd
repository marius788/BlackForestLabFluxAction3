@echo off
setlocal
set "PYTHONUTF8=1"
title NexArm - Queens Kiss V3 Live Viewer
cd /d "%~dp0"
uv run --offline --project plugin --no-sync --with mujoco python rl\check_qk_replays.py --view --expert --speed 1.5 %*
pause
