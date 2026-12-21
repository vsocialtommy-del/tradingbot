@echo off
REM Double-click to save EURUSD candle history from Claude FTMO's MT5
REM (H1 for about 3 years, M5 and M1 for the last 400 days, with the spread)
REM to logs\candles, for the EURUSD H1 backtest.
REM Read only: it does not log in, trade or touch the bots. Safe any time.
cd /d "%~dp0"
title XAU/TISM - saving EURUSD candle history
python -m bot.data.export_candles --symbol EURUSD --bot m1 --tf H1 --days 1100
python -m bot.data.export_candles --symbol EURUSD --bot m1 --tf M5 M1 --days 400
echo.
echo Done. This window closes in 30 seconds.
timeout /t 30
