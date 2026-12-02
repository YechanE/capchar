@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if errorlevel 1 goto folder_error

rem Prefer the Windows environment; keep the Linux .venv for run_gui.sh.
set "CAPCHAR_PYTHON=%~dp0.venv-win\Scripts\python.exe"
if exist "%CAPCHAR_PYTHON%" goto launch
set "CAPCHAR_PYTHON=%~dp0.venv\Scripts\python.exe"
if exist "%CAPCHAR_PYTHON%" goto launch

echo Windows Python environment was not found.
echo Create it in this folder with:
echo   python -m venv --system-site-packages .venv-win
echo   .venv-win\Scripts\python.exe -m pip install -r requirements.txt
pause
exit /b 1

:launch
echo Starting CapChar...
"%CAPCHAR_PYTHON%" "%~dp0main.py" %*
set "CAPCHAR_EXIT=%ERRORLEVEL%"
if "%CAPCHAR_EXIT%"=="0" exit /b 0
echo.
echo CapChar stopped with error %CAPCHAR_EXIT%. See the error above.
pause
exit /b %CAPCHAR_EXIT%

:folder_error
echo Could not open the CapChar folder.
pause
exit /b 1
