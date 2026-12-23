@echo off
cd /d "%~dp0"
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
if not exist .venv\Scripts\activate.bat (
    %PY% -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements-data.txt
python src\download_data.py %*
python src\inspect_data.py
python src\make_splits.py
echo.
echo Termine. Les resultats sont dans le dossier results\
pause
