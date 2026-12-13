@echo off
setlocal
cd /d "%~dp0" || exit /b 1
where cl >nul 2>nul
if errorlevel 1 call :msvc
where py >nul 2>nul
if errorlevel 1 (
    python -B -m installer %*
) else (
    py -3 -B -m installer %*
)
set "rc=%errorlevel%"
if "%rc%"=="9009" echo Install Python 3.10+ with venv and retry.
if "%~1"=="" pause
exit /b %rc%

:msvc
set "vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%vswhere%" exit /b 0
for /f "usebackq tokens=*" %%i in (`"%vswhere%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
    if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" call "%%i\VC\Auxiliary\Build\vcvars64.bat" >nul
)
exit /b 0
