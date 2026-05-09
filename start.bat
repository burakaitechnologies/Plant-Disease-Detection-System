@echo off
setlocal

cd /d "%~dp0"
title Plant Disease Detection Demo

echo.
echo ===============================================
echo  Plant Disease Detection System - Local Demo
echo ===============================================
echo.

where python >nul 2>nul
if %errorlevel%==0 (
    set "PYTHON_CMD=python"
) else (
    where py >nul 2>nul
    if %errorlevel%==0 (
        set "PYTHON_CMD=py -3"
    ) else (
        echo Python was not found. Please install Python 3.10 or newer.
        pause
        exit /b 1
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating local virtual environment...
    %PYTHON_CMD% -m venv --system-site-packages .venv
    if errorlevel 1 (
        echo Failed to create virtual environment.
        pause
        exit /b 1
    )
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 (
    echo Failed to activate virtual environment.
    pause
    exit /b 1
)

if not exist ".venv\.requirements_installed" (
    echo Installing Python packages. This can take a few minutes on first run...
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Package installation failed.
        pause
        exit /b 1
    )
    echo ready> ".venv\.requirements_installed"
) else (
    echo Dependencies already installed.
)

set "HF_HOME=%CD%\.cache\huggingface"
set "TRANSFORMERS_CACHE=%CD%\.cache\huggingface\transformers"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"

echo.
echo Starting local Gradio app...
echo If the browser does not open automatically, go to:
echo http://127.0.0.1:7860
echo.

powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 5; Start-Process 'http://127.0.0.1:7860'"
python src\app.py

echo.
echo Demo stopped.
pause
