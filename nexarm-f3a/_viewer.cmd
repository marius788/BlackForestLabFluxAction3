@echo off
rem Helper for 4-teleop.cmd / 5-record.cmd / 6-record-continue.cmd: sets F3A_TELEOP, F3A_RECORD and
rem F3A_DISPLAY. With F3A_VIEWER=1 (see _env.cmd) LeRobot runs through tools\live_view.py, a browser
rem live view that never blocks the control loop. Requires the working directory set by _env.cmd.
set "F3A_TELEOP=lerobot-teleoperate"
set "F3A_RECORD=lerobot-record"
set "F3A_DISPLAY=--display_data=false"
if not "%F3A_VIEWER%"=="1" exit /b 0
set "F3A_TELEOP=python tools\live_view.py teleoperate"
set "F3A_RECORD=python tools\live_view.py record"
set "F3A_DISPLAY=--display_data=true"
exit /b 0
