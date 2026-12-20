@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv (
  echo Lan dau: dang tao moi truong va cai thu vien, mat khoang 5-10 phut...
  python -m venv .venv
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  .venv\Scripts\python -m pip install -r requirements_demo.txt
)
.venv\Scripts\python app.py
pause
