@echo off
setlocal
set "PYTHONUTF8=1"
title NexArm - Queens Kiss - ACT
call "%~dp0_env.cmd" || (pause & exit /b 1)
uv run --project plugin --no-sync --with "accelerate>=1.14,<2" python -m rl.queens_kiss train "%~1"
set "RESULT=%ERRORLEVEL%"
pause
exit /b %RESULT%
