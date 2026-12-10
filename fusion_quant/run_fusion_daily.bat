@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

:: 优先使用 %USERPROFILE%\.local\bin\uv.exe，确保双击或计划任务稳定执行
set "UV_BIN=uv"
if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_BIN=%USERPROFILE%\.local\bin\uv.exe"

echo [FusionQuant] 正在执行交易日历感知的盘后一键闭环...
"%UV_BIN%" run python scripts/run_daily.py %*
if errorlevel 1 (
    echo [FusionQuant] 盘后闭环执行异常，退出码 %errorlevel%。
    exit /b 1
)
endlocal
