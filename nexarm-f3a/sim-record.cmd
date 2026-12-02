@echo off
setlocal
rem Windows launcher for exporting a MuJoCo simulation LeRobot v3.0 dataset.
rem Prefers %HF_LEROBOT_HOME%\local or Google Drive H:\...\lerobot\local when mounted,
rem and falls back cleanly to local ..\local when offline.

cd /d "%~dp0"
title NexArm F3A - MuJoCo Dataset Export

set "SIM_SCENE=%~dp0..\Schach\chess_scene.xml"
set "SIM_SOURCE=%~dp0..\local\V1SchachBauer_clean"
set "SIM_OUT_DIR=%~dp0..\local"
set "SIM_CAMERA_CFG=%~dp0config\sim_camera.json"

if defined HF_LEROBOT_HOME (
  if exist "%HF_LEROBOT_HOME%\local" (
    set "SIM_OUT_DIR=%HF_LEROBOT_HOME%\local"
  )
)
if /i "%SIM_OUT_DIR%"=="%~dp0..\local" (
  if exist "H:\Meine Ablage\02_ARBEIT_&_PROJEKTE\FluxAction\lerobot\local" (
    set "SIM_OUT_DIR=H:\Meine Ablage\02_ARBEIT_&_PROJEKTE\FluxAction\lerobot\local"
  )
)

if not exist "%~dp0plugin\.venv\Scripts\python.exe" (
  echo Die Plugin-Umgebung fehlt: %~dp0plugin\.venv
  echo Bitte zuerst setup.ps1 in diesem Ordner ausfuehren.
  pause
  exit /b 1
)
if not exist "%~dp0third_party\khanhthanhdev-lerobot-nexarm\sim\description\mjcf\nexarm.xml" (
  echo MuJoCo Arm-Modell fehlt unter:
  echo   %~dp0third_party\khanhthanhdev-lerobot-nexarm\sim\description\mjcf\nexarm.xml
  pause
  exit /b 1
)
if not exist "%SIM_SOURCE%\meta\info.json" (
  if exist "H:\Meine Ablage\02_ARBEIT_&_PROJEKTE\FluxAction\lerobot\local\V1SchachBauer_clean\meta\info.json" (
    set "SIM_SOURCE=H:\Meine Ablage\02_ARBEIT_&_PROJEKTE\FluxAction\lerobot\local\V1SchachBauer_clean"
  )
)
where uv >nul 2>&1 || (
  echo uv wurde nicht im PATH gefunden. Bitte installieren: https://docs.astral.sh/uv/
  pause
  exit /b 1
)

echo Starte MuJoCo-Datensatz-Export ...
echo   Quelle: "%SIM_SOURCE%"
echo   Szene:  "%SIM_SCENE%"
echo   Ziel:   "%SIM_OUT_DIR%\V1SchachBauer_sim_YYYYMMDD_HHMMSS"
echo.
uv run --project plugin --with mujoco python cloud\sim_record.py --source "%SIM_SOURCE%" --scene "%SIM_SCENE%" --camera-config "%SIM_CAMERA_CFG%" --out-dir "%SIM_OUT_DIR%" --seed 42 %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo Export fehlgeschlagen mit Exit-Code %RC%.
)
endlocal & exit /b %RC%
