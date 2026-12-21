@echo off
REM One-time setup: creates a virtual environment and installs the libraries.
cd /d "%~dp0"
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup finished. Now use run_notebook.bat or run_gui.bat
pause
