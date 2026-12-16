@echo off
setlocal
set "PYTHONUTF8=1"
title NexArm - Queens Kiss
if /i "%~1"=="check" goto check
if /i "%~1"=="continue" goto prepare
if not "%~1"=="" (
  echo Usage: record-queens-kiss.cmd [continue ^| check] [dataset]
  exit /b 2
)

:prepare
call "%~dp0_env.cmd" hw calib || (pause & exit /b 1)
call "%~dp0_viewer.cmd" || (pause & exit /b 1)
echo Pfeil rechts: Episode beenden. Pfeil links: Fehlversuch verwerfen.
echo Esc in der Reset-Pause beendet die Sitzung nach der aktuellen Episode.
if /i "%~1"=="continue" (
  python -m rl.queens_kiss continue "%~2"
) else (
  python -m rl.queens_kiss record
)
goto finished

:check
call "%~dp0_env.cmd" || (pause & exit /b 1)
python -m rl.queens_kiss check "%~2"

:finished
set "RESULT=%ERRORLEVEL%"
pause
exit /b %RESULT%
