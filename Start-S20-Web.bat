@echo off
setlocal
python "%~dp0web_operator.py"
exit /b %ERRORLEVEL%
