@echo off
title FullDive Vision v3 Training
cd /d "%~dp0.."
if not exist "reports" mkdir "reports"
echo ============================================
echo  FullDive Vision v3
echo  Beat v2 top1=14%% / baseline 12%%
echo  Log: reports\train_v3.log
echo ============================================
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "& { & '.\.venv\Scripts\python.exe' -u '.\scripts\train_vision_v3.py' --epochs 80 --batch-size 256 --patience 15 --run-name vision_v3 2>&1 | Tee-Object -FilePath '.\reports\train_v3.log' }"
echo.
echo DONE. Press any key to close.
pause
