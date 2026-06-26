@echo off
:: ============================================================
::  Live Surtitles  v5.7  STOP  (ARM64 native)
:: ============================================================
::
::  Companion to start_v5.7_arm64.bat. Run this when the show is
::  over to stop the server cleanly. The launcher script self-closes
::  after opening the UI, leaving the server running in its own
::  (minimized) console window with title "Hugo Server".
::
::  Safe to run multiple times — taskkill silently no-ops if
::  there's no Hugo Server window.
:: ============================================================

title Hugo Surtitles - Stop v5.7 [ARM64]

echo ============================================================
echo   Arret du serveur Hugo Surtitles v5.7...
echo ============================================================

:: Kill the server window by title. /F = force, /FI = filter.
taskkill /F /FI "WINDOWTITLE eq Hugo Server*" >nul 2>&1

:: Best-effort: also kill stray python processes from our v5 install.
:: (Match by command line — only python.exe whose path includes hugo-surtitles-v5.)
:: This is a belt-and-braces guard if the window title was renamed somehow.
for /f "tokens=2" %%P in ('tasklist /FO TABLE /FI "IMAGENAME eq python.exe" /NH 2^>nul') do (
    wmic process where "ProcessId=%%P" get CommandLine /value 2^>nul | findstr /I "hugo-surtitles-v5" >nul && taskkill /F /PID %%P >nul 2>&1
)

echo Done.
echo Vous pouvez fermer cette fenetre.
timeout /t 3 /nobreak >nul
exit /b 0
