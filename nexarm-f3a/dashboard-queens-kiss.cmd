@echo off
setlocal
set "PYTHONUTF8=1"
title NexArm - Queens Kiss RL Training Dashboard
cd /d "%~dp0"
echo Starte Queens Kiss RL Training Dashboard (http://127.0.0.1:8090) ...
echo Tipp: Im Browser oben zwischen "Lokal" und "Cluster (SSH)" umschalten, oder direkt mit --ssh sztu-gpu starten.
uv run --offline --project plugin --no-sync python rl\qk_dashboard.py %*
pause
