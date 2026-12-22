# Experiment log — FullDive vision track

## Why the research matters

We are not chasing a flashy “mind-reading” demo. We are measuring, on a
consumer GPU and $0 budget, how much **visual identity** is actually recoverable
from scalp EEG — then converting that into a FullDive readiness number.

That is more useful than most THINGS-EEG papers for NerveGear planning because:
- papers optimize leaderboard top-1 and stop;
- we keep top-1 **and** report a conservative FullDive readiness heuristic (currently ~6.0% for the NICE v1 champion; ~1.9% for the initial baseline);
- every failed idea is logged with a reason, so we do not pretend progress.

## Baseline (v1)

- Model: shallow Conv1d → CLIP
- Data: averaged training reps only
- Result: **top1=12.0%**, top5=29.5%, med_rank=16, mean_rank=30.63 (chance 0.5%, 61.6s)
- Failure: after epoch 10 loss kept falling but test top1 collapsed → **overfit**

## v2 (done)

Changes:
1. all 4 training repetitions (4× samples)
2. EEGNet temporal+spatial encoder
3. EEG augmentations
4. symmetric InfoNCE + learnable temperature
5. cosine LR + early stopping + best checkpoint

Result: **top1=14.0% (+2.0pp)**, top5=30.5%, top10=49%, med_rank=11
FullDive vision-read estimate: **2.18%** (was 1.86%)

What worked: early stopping stopped the overfit death spiral; median rank and
top10 improved more than top1.
What did not: hard InfoNCE + noisy single-trial EEG still leaves top1 near 14%.

## v3 (done) — win

Hypothesis held: soft CLIP targets + hybrid (reps+averaged) + wider net helped.

Result (best epoch 39, early stop 54):
- **top1=18.5%** (+4.5pp vs v2, +6.5pp vs baseline)
- **top5=46.0%** (was 30.5% / 29.5%)
- **top10=62.5%** (was 49%)
- **med_rank=6** (was 11 / 16)
- FullDive vision-read estimate: **2.91%**

What worked: soft targets improved semantic ranking a lot (top5/top10/med_rank).
What stalled: after ~epoch 39 top1 oscillated 16–18.5% — likely approaching
single-subject scalp-EEG ceiling on this split without more subjects/data.

## v4 multi-subject (done) — tiny gain

Pretrain on sub-01+02+03, fine-tune sub-01.
Best finetune epoch 19: **top1=19.0%** (+0.5pp vs v3), top5=47.5%, med_rank=6.5.
Multi-subject helped only marginally — same SNR wall, not a breakthrough.

## v5 continue-from-best (done) — plateau

Loaded v4 weights, continued: **top1=19.5%** (+0.5pp). Champion +5pp rule failed.

## SOTA NICE v1 (done) — big jump

Architecture swap to NICE TSConv + Proj_eeg/Proj_img, **64-channel** data.
Best epoch 50: **top1=37.5%** (+18pp vs 19.5%), top5=72.5%, top10=86.0%, med_rank=2, mean_rank=6.01 (115.6s).
FullDive vision-read estimate: **5.98%**.
Now in ATM/mid-SOTA band; next levers: ViT-L CLIP, 250Hz preprocess, ATM/iTransformer.

## SOTA NICE v2 ViT-L (done) — regression

ViT-L-14 features + multi-subject (`sub-01`, `sub-02`) warm-start from champion.
Best epoch 3: **top1=23.5%** (−14pp vs champion), top5=51.5%, top10=69.0%, med_rank=5, mean_rank=11.66 (130.6s).
FullDive vision-read estimate: **3.72%**. Stronger CLIP alone did not help under this
protocol; champion remains NICE v1 @ 37.5%.
