@echo off
setlocal
title NexArm - Queens Kiss Starter
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\run_queens_kiss.ps1" %*
exit /b %ERRORLEVEL%
