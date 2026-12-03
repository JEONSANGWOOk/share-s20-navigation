@echo off
setlocal
if not defined ISAAC_DIR set "ISAAC_DIR=D:\isaac-sim-standalone-6.2.0-windows-x86_64"
if not exist "%ISAAC_DIR%\python.bat" (
    echo Isaac Sim was not found at "%ISAAC_DIR%".
    exit /b 1
)
pushd "%ISAAC_DIR%"
call python.bat "%~dp0open_gaussian_navigation.py"
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
