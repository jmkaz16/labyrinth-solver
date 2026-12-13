@echo off
rem Opens the graphical interface (docs/gui.md)
cd /d "%~dp0"
set PY=python
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe
"%PY%" solver\gui.py %*
if errorlevel 1 pause
