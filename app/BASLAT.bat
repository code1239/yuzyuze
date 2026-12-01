@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Sanal ortam olusturuluyor...
  py -3.13 -m venv .venv || python -m venv .venv
  .venv\Scripts\python.exe -m pip install -q -r requirements.txt
)

if not exist "web\dist\index.html" (
  echo [2/3] Arayuz derleniyor...
  pushd web
  call npm ci
  call npm run build
  popd
)

echo [3/3] Uygulama baslatiliyor: http://127.0.0.1:7860
start "" http://127.0.0.1:7860
.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 7860
pause
