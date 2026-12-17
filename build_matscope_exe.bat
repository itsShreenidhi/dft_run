@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run start_matscope.bat once to create the isolated environment first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements-build.txt
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --distpath release-dist MatScope.spec
if errorlevel 1 goto :failed
echo Build complete: release-dist\MatScope\MatScope.exe
pause
exit /b 0
:failed
echo The executable build failed. Read the build output above.
pause
exit /b 1
