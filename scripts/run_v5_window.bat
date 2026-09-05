@echo off
title FullDive Vision v5 CONTINUE from best
cd /d "%~dp0.."
if not exist "reports" mkdir "reports"
echo ============================================
echo  v5 CONTINUE from v4 champion (19.0%% top1)
echo  New champion if +5pp or more
echo  Log: reports\train_v5.log
echo ============================================
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "& { & '.\.venv\Scripts\python.exe' -u '.\scripts\train_vision_v5_continue.py' --init-ckpt '.\reports\vision_v4_ms_sub-01.pt' --epochs 50 --lr 3e-5 --patience 15 --tta-views 8 --champion-gain-pp 5 --run-name vision_v5_continue 2>&1 | Tee-Object -FilePath '.\reports\train_v5.log' }"
echo.
echo DONE. Press any key to close.
pause
