@echo off
title FullDive Vision v4 Multi-Subject
cd /d "%~dp0.."
if not exist "reports" mkdir "reports"
echo ============================================
echo  FullDive Vision v4 MULTI-SUBJECT
echo  Beat v3 top1=18.5%%
echo  Log: reports\train_v4.log
echo ============================================
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "& { & '.\.venv\Scripts\python.exe' -u '.\scripts\train_vision_v4_ms.py' --subjects sub-01 sub-02 sub-03 --eval-subject sub-01 --pretrain-epochs 25 --finetune-epochs 40 --batch-size 256 --patience 12 --run-name vision_v4_ms 2>&1 | Tee-Object -FilePath '.\reports\train_v4.log' }"
echo.
echo DONE. Press any key to close.
pause
