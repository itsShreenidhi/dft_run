@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher ^(py^) was not found. Install Python 3.10 or newer from python.org and enable the launcher.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" py -3 -m venv .venv
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :failed
type nul > ".venv\.matscope-dependencies-ready"
echo MatScope dependencies are ready. Launch with start_matscope.bat.
pause
exit /b 0
:failed
echo Dependency setup failed. Check the error above.
pause
exit /b 1
