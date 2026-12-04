@echo off
setlocal
set "ROS_DOMAIN_ID=37"
set "RMW_IMPLEMENTATION=rmw_zenoh_cpp"
set "ZENOH_CONFIG_OVERRIDE=connect/endpoints=["tcp/127.0.0.1:17447"]"
set "PIXI=%~dp0.tools\pixi\pixi.exe"
if not exist "%PIXI%" set "PIXI=pixi"
"%PIXI%" run --manifest-path "%~dp0pixi.toml" --locked python "%~dp0s20_rviz.py"
exit /b %ERRORLEVEL%
