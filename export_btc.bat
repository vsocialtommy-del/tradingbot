@echo off
REM One-off: save ~13 months of BTCUSD M1 + M5 candles from the Claude FTMO MT5 for a backtest (22 Dec 2026).
REM Read only: it does not log in, trade or touch the bots.
cd /d "%~dp0"
title XAU/TISM - saving BTCUSD candles
python -m bot.data.export_candles --days 400 --bot m1 --tf M1 M5 --symbol BTCUSD
echo.
echo Done. This window closes in 15 seconds.
timeout /t 15
