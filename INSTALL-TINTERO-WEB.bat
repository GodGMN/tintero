@echo off
setlocal
call "%~dp0INSTALL-TINTERO.bat" --web %*
set "rc=%errorlevel%"
if not "%rc%"=="0" pause
exit /b %rc%
