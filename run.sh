#!/bin/bash

echo "========================================"
echo "Cotton Leaf Disease Detector"
echo "========================================"
echo ""
echo "Checking Python installation..."
python3 --version || { echo "ERROR: Python 3 is not installed"; exit 1; }
echo ""
echo "Installing/updating dependencies..."
pip3 install -r requirements.txt
echo ""
echo "Starting Flask application..."
echo ""
echo "Open http://localhost:5000 in your browser"
echo "Press Ctrl+C to stop the server"
echo ""
python3 app.py

