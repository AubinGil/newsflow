@echo off
REM Open the local Newsflow demo in a browser. Pass extra arguments straight through,
REM e.g. "Start Newsflow.bat --port 8765" when 8080 is taken.
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Newsflow is not set up yet.
    echo Run scripts\setup.ps1 from PowerShell first, then try again.
    echo.
    pause
    exit /b 1
)

echo Starting Newsflow. The first load takes several seconds on CPU.
echo Close this window or press Ctrl+C to stop the server.
echo.
".venv\Scripts\python.exe" -m src.serve.local %*

if errorlevel 1 (
    echo.
    echo Newsflow exited with an error. The message above says why.
    pause
)
endlocal
