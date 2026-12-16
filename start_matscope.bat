@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher ^(py^) was not found. Install Python 3.10 or newer from python.org and enable the launcher.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating an isolated MatScope environment...
  py -3 -m venv .venv
  if errorlevel 1 goto :failed
)

if not exist ".venv\.matscope-dependencies-ready" (
  echo Installing MatScope dependencies. This can take a few minutes on first launch...
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
  if errorlevel 1 goto :failed
  type nul > ".venv\.matscope-dependencies-ready"
)

echo Starting MatScope on this computer only...
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.headless false
if errorlevel 1 goto :failed
exit /b 0

:failed
echo MatScope could not start. Read the error above, then run setup_matscope.bat to repair the environment.
pause
exit /b 1

