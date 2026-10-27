@echo off
rem 가짜 장치로 CapChar GUI 실행. 실제 장비는: .venv\Scripts\python main.py --hardware
chcp 65001 > nul
cd /d "%~dp0"
.venv\Scripts\python main.py %*
if errorlevel 1 pause
