@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

:: 优先使用 %USERPROFILE%\.local\bin\uv.exe，未找到时回退 PATH 中的 uv
set "UV_BIN=uv"
if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_BIN=%USERPROFILE%\.local\bin\uv.exe"

echo [FusionQuant] 正在启动本地融合量化复盘看板 (http://127.0.0.1:8866) ...
"%UV_BIN%" run python scripts/run_dashboard.py --open-browser %*
if errorlevel 1 (
    echo [FusionQuant] 看板启动失败，请检查依赖或端口占用。
    pause
)
endlocal
