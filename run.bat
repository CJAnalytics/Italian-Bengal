@echo off
cd /d "%~dp0"

echo Starting Flask server...
start "Flask - dl_data_load" cmd /k "venv\Scripts\activate.bat && python app.py"

echo Waiting for server to start...
timeout /t 3 /nobreak > nul

echo Opening browser...
start "" "C:\Program Files\Google\Chrome\Application\chrome.exe" --incognito "http://127.0.0.1:5000"

echo Done. Flask is running in a separate window.
