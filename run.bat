@echo off
title SDAS PRO
cd /d "%~dp0"
python main.py %*
if errorlevel 1 (
    echo.
    echo SDAS PRO stopped with an error. Run selftest.bat to diagnose.
    pause
)
