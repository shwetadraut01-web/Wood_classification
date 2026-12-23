@echo off
title Wood Analysis System
echo ===================================================
echo  Starting Wood Analysis & Furniture Recommendation
echo ===================================================
echo.

if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found at .\venv
    echo Please make sure the venv directory exists.
    pause
    exit /b 1
)

call .\venv\Scripts\activate.bat
streamlit run app.py

pause
