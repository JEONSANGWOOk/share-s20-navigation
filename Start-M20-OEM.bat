@echo off
setlocal
cd /d "%~dp0"
if not defined ROS_DOMAIN_ID set "ROS_DOMAIN_ID=38"
if not defined RMW_IMPLEMENTATION set "RMW_IMPLEMENTATION=rmw_fastrtps_cpp"
".tools\pixi\pixi.exe" run --no-install python "%~dp0m20_sdk_bridge.py" %*
exit /b %ERRORLEVEL%
