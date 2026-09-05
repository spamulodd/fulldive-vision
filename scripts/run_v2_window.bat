@echo off
title FullDive Vision v2 Training
cd /d "%~dp0.."
if not exist "reports" mkdir "reports"
echo ============================================
echo  FullDive Vision v2 - separate Windows window
echo  Baseline to beat: top1=12%%  top5=29.5%%
echo  Log also mirrored to reports\train_v2.log
echo ============================================
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "& { $ErrorActionPreference='Stop'; & '.\.venv\Scripts\python.exe' -u '.\scripts\train_vision_v2.py' --epochs 60 --batch-size 256 --patience 12 --run-name vision_v2 2>&1 | Tee-Object -FilePath '.\reports\train_v2.log' }"
echo.
echo DONE. Press any key to close.
pause
