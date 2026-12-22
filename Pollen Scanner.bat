@echo off
rem Double-click this file to open the Pollen Scanner window.
rem It uses the folder this file sits in, so the whole project folder can be moved.
setlocal
set "ROOT=%~dp0"
set "PYW=%ROOT%.venv-rocm\Scripts\pythonw.exe"
set "PY=%ROOT%.venv-rocm\Scripts\python.exe"
set "GUI=%ROOT%scripts\scan_gui.py"

if not exist "%GUI%" goto :nogui
if exist "%PYW%" goto :runw
if exist "%PY%" goto :run
goto :novenv

:runw
start "" "%PYW%" "%GUI%"
exit /b 0

:run
start "Pollen Scanner" /min "%PY%" "%GUI%"
exit /b 0

:nogui
echo.
echo  Pollen Scanner cannot start: the file below is missing.
echo.
echo      %GUI%
echo.
echo  Keep "Pollen Scanner.bat" inside the project folder, next to the "scripts" folder.
echo.
pause
exit /b 1

:novenv
echo.
echo  Pollen Scanner cannot start: its Python environment is missing.
echo.
echo  It should be in this folder:
echo      %ROOT%.venv-rocm
echo.
echo  If the project folder was copied from another computer, the ".venv-rocm"
echo  folder has to be set up again on this one. Ask whoever installed the
echo  project to do that, then double-click this file again.
echo.
pause
exit /b 1
