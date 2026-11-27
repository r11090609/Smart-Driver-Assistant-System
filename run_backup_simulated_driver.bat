@echo off
REM Backup if the webcam fails: uses a SIMULATED driver clip (clearly labelled on screen).
title SDAS PRO - backup (simulated driver clip)
cd /d "%~dp0"
python main.py --driver tests\driver_sim_SIMULATED.mp4 %*
pause
