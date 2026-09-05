@echo off
title FullDive SOTA NICE track
cd /d "%~dp0.."
if not exist "reports" mkdir "reports"
echo ============================================
echo  SOTA track: NICE architecture
echo  Target direction: ~50%% top-1 literature
echo  Log: reports\train_sota_nice.log
echo ============================================
REM Prefer 63ch if present, else 17ch
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ch='17'; if (Test-Path 'E:\fulldive-vision-data\things-eeg2\preprocessed_63') { $hits=Get-ChildItem 'E:\fulldive-vision-data\things-eeg2\preprocessed_63' -Recurse -Filter 'preprocessed_eeg_training.npy' | Where-Object { $_.FullName -match 'sub-01' }; if ($hits) { $ch='63' } }; Write-Host ('Using channels=' + $ch); & '.\.venv\Scripts\python.exe' -u '.\scripts\train_sota_nice.py' --channels $ch --subject sub-01 --clip-model ViT-B-32 --epochs 80 --batch-size 512 --patience 20 --run-name sota_nice_v1 2>&1 | Tee-Object -FilePath '.\reports\train_sota_nice.log'"
echo.
echo DONE. Press any key to close.
pause
