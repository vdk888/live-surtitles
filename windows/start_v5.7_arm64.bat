@echo off
:: ============================================================
::  Live Surtitles  (v5.7 / ARM64 native - PREFERRED)
:: ============================================================
::
::  v5.7 launcher dedicated to the new install at:
::    C:\live-surtitles\
::
::  Companion to install_v5.7_arm64.bat and stop_v5.7_arm64.bat.
::
::  Why v5.7 (vs v3 / v4):
::    - Tier 3 emergency rescue + empirical pace_table fallback
::    - Cockpit (admin.html) with live position/cascade/audio
::    - Audio recording (lossless WAV, 14-day retention)
::    - Re-anchored projection on every match (not just GOTO)
::    - UX hardening: self-closing launcher, no panic-key trap
::
::  Same Snapdragon perf path as v3:
::    Python 3.12 ARM64 native at windows\python-arm64\
::    RTF ~0.39 (comfortably real-time on Snapdragon).
:: ============================================================

title Live Surtitles v5.7 [ARM64 NATIVE]

set PROJECTDIR=C:\live-surtitles
set PYTHON=%PROJECTDIR%\windows\python-arm64\python.exe
set SERVER=%PROJECTDIR%\server.py
set LAUNCH_UI=%PROJECTDIR%\windows\launch_ui.ps1

if not exist "%PYTHON%" (
    echo.
    echo ERROR: ARM64 Python not found at:
    echo   %PYTHON%
    echo.
    echo Run install_v5.7_arm64.bat first.
    echo.
    pause
    exit /b 1
)

if not exist "%SERVER%" (
    echo.
    echo ERROR: server.py not found at:
    echo   %SERVER%
    echo.
    echo The v5.7 install at %PROJECTDIR% looks incomplete.
    echo.
    pause
    exit /b 1
)

cd /d "%PROJECTDIR%"

echo ============================================================
echo   Live Surtitles  v5.7  [ARM64 NATIVE]
echo ============================================================
"%PYTHON%" -c "import platform; print('   Python:', platform.python_version(), '/', platform.machine())"
echo   Demarrage du serveur...
echo   (Cette fenetre va se fermer automatiquement.)
echo   Pour arreter le serveur apres le spectacle: stop_v5.7_arm64.bat
echo ============================================================

:: v5.7 UX fix: launch server in a SEPARATE minimized console window.
:: Without /B, the server is a true detached process — closing this
:: launcher window does NOT kill the server. Prevents accidental
:: keypresses during the show from killing the server.
start "Hugo Server" /MIN "%PYTHON%" "%SERVER%" --model small

:: Wait up to 30s for the server to start accepting connections.
:: Probe /display.html on 127.0.0.1 (NOT localhost):
:: - aiohttp binds on IPv4 only; Windows resolves localhost to ::1 (IPv6)
::   first, which times out before falling back, burning the full loop.
:: - /display.html is a real route (aiohttp has no root handler — `/` hangs).
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "for ($i=0; $i -lt 30; $i++) { try { Invoke-WebRequest -Uri http://127.0.0.1:8765/display.html -UseBasicParsing -TimeoutSec 1 -ErrorAction Stop | Out-Null; Write-Host 'Serveur pret.'; break } catch { Start-Sleep -Seconds 1 } }"

:: Launch display.html on the external monitor (fullscreen) and
:: operator.html on the laptop screen. Auto-detects monitor layout.
if exist "%LAUNCH_UI%" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%LAUNCH_UI%"
) else (
    :: Fallback to legacy single-screen open if launcher script is missing.
    start "" http://localhost:8765/display.html
    timeout /t 2 /nobreak >nul
    start "" http://localhost:8765/operator.html
)

:: Done — close this launcher window. The server keeps running in
:: its own minimized window. Use stop_v5.7_arm64.bat to stop cleanly.
exit /b 0
