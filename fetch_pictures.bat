@echo off
REM Double-click to copy the saved trade pictures (last 30 days, both bots)
REM to logs\journal on this laptop, so Claude can read them.
REM Safe to run any time: pictures already copied are skipped.
REM Does not touch the bots or trading.
cd /d "%~dp0"
title XAU/TISM - copying trade pictures
python -m bot.journal.fetch --days 30
echo.
echo Done. This window closes in 15 seconds.
timeout /t 15
