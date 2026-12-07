@echo off
cd /d "%~dp0"
if not exist runtime mkdir runtime
type nul > runtime\stop.flag
echo.
echo   已发出停止指令
echo   程序会在当前这一步做完后停下，鼠标键盘马上放开。
echo.
timeout /t 4 >nul
