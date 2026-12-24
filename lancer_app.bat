@echo off
cd /d "%~dp0"
if exist "C:\Users\VMI\anaconda3\python.exe" (
    "C:\Users\VMI\anaconda3\python.exe" app\app_ids.py
) else (
    python app\app_ids.py
)
pause
