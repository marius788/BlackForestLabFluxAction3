@echo off
rem Common environment for all nexarm-f3a launchers.
rem Usage inside a launcher:  call "%~dp0_env.cmd" [hw] || (pause & exit /b 1)
rem   hw = additionally refuse to start while another LeRobot process holds the arms.
rem   calib (second argument) = additionally require both calibration files.

rem ---- Edit here when Windows assigns other COM ports (Device Manager -> USB-SERIAL CH340) ----
rem ---- or set them before the start, in PowerShell:  $env:F3A_FOLLOWER_PORT = "COM5" ----
if not defined F3A_FOLLOWER_PORT set "F3A_FOLLOWER_PORT=COM27"
if not defined F3A_LEADER_PORT set "F3A_LEADER_PORT=COM26"
rem ---- Datasets live on Google Drive, same place as before. Calibration stays in this folder. ----
if not defined HF_LEROBOT_HOME set "HF_LEROBOT_HOME=H:\Meine Ablage\01_STUDIUM_HKA\03_WS_26_27_Shenzhen\Reinforcement_Learning\FluxAction\lerobot"
rem ---- Dataset name prefix (a timestamp is appended per recording session) and target size ----
set "F3A_DATASET=nexarm_f3a_stack_boxes"
set "F3A_TARGET_EPISODES=20"
rem ---- Default English task instruction and inference server URL for FLUX 3 Action ----
rem The adapter trained on Mario12355/nexarm_chess_v2_so101 knows exactly these three instructions:
rem   move the white pawn from d2 to d4 / from e2 to e4 / from f2 to f4
rem Another one per run: 7-inference-dryrun.cmd --task "move the white pawn from d2 to d4"
set "F3A_TASK=move the white pawn from e2 to e4"
set "F3A_SERVER_URL=http://127.0.0.1:8000"
rem ---- Live camera view in the browser during teleoperation / recording: 0 = off, 1 = on ----
rem tools\live_view.py: the control loop only hands over the newest frames, a slow or closed browser
rem tab cannot stop the arm. (The former rerun viewer blocked the loop: seen 2026-11-13 and 2026-12-10.)
set "F3A_VIEWER=1"
rem Page: http://127.0.0.1:9890/  (opens by itself; an already open tab reconnects)
set "F3A_VIEWER_PORT=9890"

set "F3A_ROOT=%~dp0"
set "F3A_VENV=%~dp0plugin\.venv"

if not exist "%F3A_VENV%\Scripts\lerobot-record.exe" (
  echo Die Plugin-Umgebung fehlt: %F3A_VENV%
  echo Bitte zuerst setup.ps1 in diesem Ordner ausfuehren.
  exit /b 1
)
if not exist "%HF_LEROBOT_HOME%" (
  echo Der Datensatz-Ordner ist nicht erreichbar:
  rem Quoted on purpose: the path contains an ampersand.
  echo   "%HF_LEROBOT_HOME%"
  echo Google Drive starten oder HF_LEROBOT_HOME in _env.cmd anpassen.
  exit /b 1
)
if /i "%~1"=="hw" (
  powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(python|lerobot-)' -and $_.CommandLine -match 'lerobot[-_](teleoperate|record|rollout|calibrate)|live_view\.py' }) { exit 1 }"
  if errorlevel 1 (
    echo Es laeuft bereits eine Teleoperation, Aufnahme oder Kalibrierung und belegt die Arme.
    echo Bitte dort zuerst mit Strg+C beenden und dann neu starten.
    exit /b 1
  )
)
if /i "%~2"=="calib" (
  if not exist "%~dp0calibration\follower\follower.json" (
    echo Die Follower-Kalibrierung fehlt noch.
    echo Bitte zuerst 1-calibrate-follower.cmd und danach 2-calibrate-leader.cmd ausfuehren.
    exit /b 1
  )
  if not exist "%~dp0calibration\leader\leader.json" (
    echo Die Leader-Kalibrierung fehlt noch.
    echo Bitte zuerst 2-calibrate-leader.cmd ausfuehren.
    exit /b 1
  )
)
set "PATH=%F3A_VENV%\Scripts;%PATH%"
rem All configs use paths relative to this folder (config\..., calibration\...).
cd /d "%~dp0"
exit /b 0

