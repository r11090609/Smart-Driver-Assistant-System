@echo off
title SDAS PRO - install
echo ============================================================
echo   SDAS PRO - installing requirements
echo ============================================================
echo.
echo Removing any plain OpenCV (it conflicts with the contrib build)...
python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
echo.
echo Installing OpenCV contrib 4.10.0.84 and NumPy...
python -m pip install "opencv-contrib-python==4.10.0.84" numpy
if errorlevel 1 (
    echo.
    echo Installation failed. Check your internet connection and that Python is installed.
    pause
    exit /b 1
)
echo.
echo Running the self-check...
python selftest.py
echo.
pause
