@echo off
chcp 65001 >nul
title Demo TCF-Net
set PYTHONUTF8=1
cd /d "%~dp0"
set "MT=%LOCALAPPDATA%\DemoTCF"
if exist "%MT%\cai_xong.txt" goto chay
echo ============================================================
echo  Lan dau: dang cai thu vien, can mang, khoang 5-15 phut.
echo  Khong dong cua so nay.
echo ============================================================
set PY=
for %%v in (3.14 3.13 3.12) do if not defined PY (py -%%v -c "import sys" >nul 2>&1 && set PY=py -%%v)
if not defined PY (python -c "import sys; assert (3,12) <= sys.version_info[:2] <= (3,14)" >nul 2>&1 && set PY=python)
if not defined PY goto thieupython
echo Dung Python: %PY%
if exist "%MT%" rmdir /s /q "%MT%"
%PY% -m venv "%MT%" || goto loi
"%MT%\Scripts\python.exe" -m pip install --only-binary=:all: -r requirements.txt || goto loi
"%MT%\Scripts\python.exe" app.py --kiem-tra || goto loi
echo xong> "%MT%\cai_xong.txt"
:chay
echo Dang mo demo... Trinh duyet se tu mo. Dong cua so nay de tat demo.
"%MT%\Scripts\python.exe" app.py
pause
exit /b
:thieupython
echo.
echo CHUA CO PYTHON 3.12 - 3.14. Vao python.org tai Python 3.12,
echo khi cai nho tich o "Add python.exe to PATH", roi bam lai tep nay.
pause
exit /b
:loi
echo.
echo CO LOI. Chup man hinh ca cua so nay gui lai.
pause
