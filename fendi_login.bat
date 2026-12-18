@echo off
REM One-off: log in to Telegram for Fendi mode and pick his group
cd /d "%~dp0"
pip install -q telethon
python -m bot.fendi.login
pause
