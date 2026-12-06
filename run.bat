@echo off
cd /d "%~dp0"
echo Installing libraries...
python -m pip install -r requirements.txt
echo.
echo Training the model (about 40 seconds)...
python train.py
echo.
echo Starting the chatbot. Open http://127.0.0.1:5000 in your browser. Press Ctrl+C to stop.
python app.py
pause
