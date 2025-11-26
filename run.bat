@echo off
echo ========================================
echo Cotton Leaf Disease Detector
echo ========================================
echo.
echo Checking Python installation...
python --version
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    pause
    exit /b 1
)
echo.
echo Installing/updating dependencies...
pip install -r requirements.txt
echo.
echo Starting Flask application...
echo.
echo Open http://localhost:5000 in your browser
echo Press Ctrl+C to stop the server
echo.
python app.py
pause

