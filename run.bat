@echo off
REM AttentionLab — one-line start (Windows, stage laptop)
cd /d %~dp0
echo Starting AttentionLab on http://localhost:8000
python -m uvicorn app.main:app --port 8000
pause
