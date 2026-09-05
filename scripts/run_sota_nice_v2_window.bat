@echo off
title FullDive SOTA NICE v2 ViT-L
cd /d "%~dp0.."
if not exist "reports" mkdir "reports"
echo ============================================
echo  SOTA NICE v2 + ViT-L-14  (VRAM-safe fp16)
echo  Prev champion: 37.5%%  / target ~50%%
echo  Log also: reports\train_sota_nice_v2.log
echo  Close heavy GPU apps if encode is slow/OOM
echo ============================================
set PYTHONUNBUFFERED=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
".venv\Scripts\python.exe" -u "scripts\train_sota_nice_v2.py" --subjects sub-01 sub-02 --eval-subject sub-01 --channels 63 --clip-model ViT-L-14 --clip-pretrained openai --epochs 100 --batch-size 128 --lr 1e-4 --patience 25 --run-name sota_nice_v2_vitl
echo.
echo Exit code: %ERRORLEVEL%
echo DONE. Press any key to close.
pause
