@echo off
REM Double-click to save the MT5 candle history (XAUUSD M1 and M5, with the
REM spread, last 400 days) from both bots' MT5 terminals to logs\candles,
REM so Claude can backtest on real candles.
REM Read only: it does not log in, trade or touch the bots. Safe any time.
cd /d "%~dp0"
title XAU/TISM - saving candle history
python -m bot.data.export_candles --days 400
echo.
echo Done. This window closes in 15 seconds.
timeout /t 15
