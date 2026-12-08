@echo off
setlocal
python "%~dp0start_slam_nav.py" %*
exit /b %ERRORLEVEL%
