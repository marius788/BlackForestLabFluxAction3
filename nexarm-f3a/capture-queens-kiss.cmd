@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
title Queens Kiss - Nur Brettkamera
echo Inferenz, Teleoperation und Kameratest vorher beenden.
echo Nur die Kamera wird geoeffnet. Das Programm kann den Arm NICHT stoppen.
echo Vor Arbeiten am Brett den Arm nach Laborvorgabe sichern.
if not exist "plugin\.venv\Scripts\python.exe" (
  echo Python-Umgebung fehlt. Bitte zuerst setup.ps1 ausfuehren.
  pause
  exit /b 1
)
"plugin\.venv\Scripts\python.exe" tools\capture_qk_scene.py %*
if errorlevel 1 (
  pause
  exit /b 1
)
