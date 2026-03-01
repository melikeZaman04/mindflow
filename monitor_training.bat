@echo off
REM Monitor Condition B Training Progress
echo ============================================
echo CONDITION B TRAINING MONITOR
echo ============================================
echo.

:loop
cls
echo [%date% %time%] Checking training progress...
echo.

REM Check if log file exists
if not exist "outputs\conditionB_final.log" (
    echo Log file not found yet...
    timeout /t 10 /nobreak >nul
    goto loop
)

REM Show log size
for %%A in (outputs\conditionB_final.log) do (
    echo Log file size: %%~zA bytes
)
echo.

REM Show last 30 lines
echo === LAST 30 LINES ===
powershell -Command "Get-Content outputs\conditionB_final.log -Tail 30"
echo.
echo ==========================================
echo Press Ctrl+C to stop monitoring
echo Refreshing in 20 seconds...
timeout /t 20 /nobreak >nul
goto loop
