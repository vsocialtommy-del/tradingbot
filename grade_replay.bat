@echo off
REM Double-click once: puts the 71 M5 zones from the 12-month replay on the
REM dashboard's GRADE ZONES (BLIND) screen. No trading, bots keep running.
cd /d "%~dp0"
title XAU/TISM - replay zones for grading
git pull --ff-only
python -m bot.journal.grade_replay
echo.
echo This window closes in 20 seconds.
timeout /t 20
