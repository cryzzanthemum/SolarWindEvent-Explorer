@echo off
title Solar Wind Event Explorer
cd /d "C:\Users\krish\.gemini\antigravity\scratch\solar-wind-anomaly"
echo Starting Solar Wind Event Explorer...
echo Your browser will open automatically at http://localhost:8501
echo Close this window whenever you want to stop the app.
echo.
".venv\Scripts\streamlit.exe" run "app\streamlit_app.py" --server.port 8501
pause
