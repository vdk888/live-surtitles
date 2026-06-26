@echo off
title Hugo Surtitles v5.7 - ARM64 Native Installation
echo ============================================================
echo   HUGO SURTITLES v5.7 - ARM64 NATIVE INSTALL (Snapdragon)
echo ============================================================
echo.
echo This script installs an ARM64-native Python + onnxruntime
echo into the v5.7 install at:
echo   C:\live-surtitles\windows\python-arm64\
echo.
echo Side-by-side with any prior v3/v4 install. Nothing else is
echo modified.
echo.
echo Why ARM64 native: x86 Python on Snapdragon runs through Prism
echo emulation, adding 30-50%% latency. Native ARM64 = 2-3x faster
echo inference for free, no code change.
echo.
echo Cost: ~10 min download + install.
echo ============================================================
echo.

set BASEDIR=%~dp0
cd /d "%BASEDIR%"

:: Sanity-check: this only matters on ARM64 Windows
if /I not "%PROCESSOR_ARCHITECTURE%"=="ARM64" (
    echo WARNING: This machine is %PROCESSOR_ARCHITECTURE%, not ARM64.
    echo The ARM64 install will not run faster on a non-ARM CPU.
    echo You can still run this to validate the script, but for real
    echo perf gains you need an ARM64 Windows machine.
    echo.
    pause
)

set PYTHON_DIR=%BASEDIR%python-arm64
set PYTHON_EXE=%PYTHON_DIR%\python.exe

if exist "%PYTHON_EXE%" (
    echo ARM64 Python already installed at %PYTHON_DIR%
    goto :install_packages
)

echo [1/4] Downloading ARM64 Python 3.12.7 installer...
:: ARM64-native Python build from python.org
powershell -Command "Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.12.7/python-3.12.7-arm64.exe' -OutFile 'python-arm64-installer.exe'"
if errorlevel 1 (
    echo ERROR: Failed to download ARM64 Python.
    pause
    exit /b 1
)

echo [2/4] Installing ARM64 Python to %PYTHON_DIR% ...
:: TargetDir places it in a self-contained folder so it never collides
:: with the existing x86 Python in PATH.
python-arm64-installer.exe /passive InstallAllUsers=0 PrependPath=0 Include_test=0 ^
    TargetDir="%PYTHON_DIR%" Shortcuts=0 AssociateFiles=0
del python-arm64-installer.exe 2>nul

if not exist "%PYTHON_EXE%" (
    echo ERROR: ARM64 Python install did not produce %PYTHON_EXE%
    pause
    exit /b 1
)

echo Found: %PYTHON_EXE%
"%PYTHON_EXE%" --version
"%PYTHON_EXE%" -c "import platform; print('Arch:', platform.machine())"

:install_packages
echo.
echo [3/4] Installing ARM64-native packages...
"%PYTHON_EXE%" -m pip install --upgrade pip --quiet

echo Installing onnxruntime (ARM64-native)...
"%PYTHON_EXE%" -m pip install --no-warn-script-location "onnxruntime>=1.19.0"

echo Installing onnx-asr (Parakeet wrapper) + audio I/O...
"%PYTHON_EXE%" -m pip install --no-warn-script-location ^
    "onnx-asr[hub]>=0.10.0" ^
    sounddevice ^
    aiohttp ^
    numpy

if errorlevel 1 (
    echo ERROR: Package install failed.
    pause
    exit /b 1
)

:: Skip faster-whisper / silero-vad on ARM64 — both depend on PyTorch
:: which has weak ARM64 wheels. Parakeet is our primary.
:: (Energy-based VAD in server.py works fine without Silero.)

echo.
echo [4/4] Pre-fetching Parakeet model (shared with x86 install)...
"%PYTHON_EXE%" -c "import onnx_asr; m = onnx_asr.load_model('nemo-parakeet-tdt-0.6b-v3', quantization='int8'); print('Parakeet ready (ARM64-native).')"
if errorlevel 1 (
    echo WARNING: Parakeet download or load failed. Check error above.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   ARM64 v5.7 INSTALL COMPLETE!
echo.
echo   To run the server:
echo     Double-click start_v5.7_arm64.bat
echo     (or the desktop shortcut "Hugo Surtitles v5.7 [Snapdragon]")
echo.
echo   To stop after the show:
echo     Double-click stop_v5.7_arm64.bat
echo ============================================================
echo.
pause
