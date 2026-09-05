# FullDive Vision — EEG → Image Retrieval

Consumer-GPU research track: how well can non-invasive **EEG** recover *which image a person saw*, and what that means for NerveGear-style FullDive vision.

**Best result (so far): 37.5% top-1 / 72.5% top-5** on THINGS-EEG2 200-way zero-shot (chance = 0.5% / 2.5%).

Hardware used: **GTX 1660 SUPER 6GB**, Ryzen 7 2700, **$0** cloud budget.

---

## Results

200-way image retrieval on THINGS-EEG2, subject `sub-01` (unless noted).

| Run | Setup | Top-1 | Top-5 | Med rank |
|---|---|---:|---:|---:|
| Chance | random | 0.5% | 2.5% | 100 |
| v1 baseline | Conv1d → CLIP ViT-B/32, 17ch | 12.0% | 29.5% | 16 |
| v2 | EEGNet + reps + aug | 14.0% | 30.5% | 11 |
| v3 | soft CLIP + hybrid data | 18.5% | 46.0% | 6 |
| v4 | multi-subject pretrain | 19.0% | 47.5% | 6.5 |
| v5 | continue-from-best | 19.5% | 44.5% | 7.5 |
| **NICE v1 (champion)** | **NICE TSConv, 64ch, ViT-B/32** | **37.5%** | **72.5%** | **2** |
| NICE v2 | ViT-L/14 + multi-sub (failed vs champ) | 23.5% | 51.5% | 5 |

**Takeaway:** architecture + channel count mattered far more than “just fine-tune longer”.  
ViT-L on this setup did **not** beat the NICE+ViT-B champion (warm-start / protocol mismatch) — logged honestly for the portfolio.

Where this sits in literature (same 200-way THINGS-EEG2 idea):

- classic NICE / NICE-LLM band ≈ **15–20%** top-1  
- our champion ≈ **mid ATM band (~30–40%)**  
- claimed strong SOTA ≈ **~50%+** (heavier pipelines)  
- **100% is not reported** for scalp EEG on this task

---

## What problem this solves

```
image on screen → visual cortex → EEG → model → rank candidate images
```

We measure **vision Read**: recovering image identity from brain signals.  
That is a prerequisite brick for FullDive / BCI; it is **not** sensory write-in and not a finished NerveGear helmet.

Two numbers people often confuse:

1. **Top-1 / Top-5** — how often we correctly identify the seen image.  
2. **FullDive readiness %** — a stricter translation of retrieval into “immersive vision readiness” (still single digits). For portfolio storytelling, lead with top-1/top-5.

---

## Method (champion)

- Dataset: [THINGS-EEG2](https://doi.org/10.1016/j.neuroimage.2022.119754) (Gifford et al.)
- Encoder: **NICE-style TSConv** + `Proj_eeg` / `Proj_img` ([Song et al., ICLR 2024](https://github.com/eeyhsong/NICE-EEG))
- Image tower: OpenCLIP **ViT-B/32**
- Loss: symmetric InfoNCE
- Input: 64-channel preprocessed EEG, post-stimulus window, averaged repetitions

---

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# download THINGS-EEG2 (EEG + images) to E:\fulldive-vision-data\...
python scripts\download_things_eeg2.py --subjects sub-01

# 17ch baseline path, or 64ch NICE track after downloading *63_channels* zips
python scripts\train_sota_nice.py --channels 63 --subject sub-01
```

Metrics JSON land in `reports/`. Checkpoints (`*.pt`) are gitignored (large); regenerate with the scripts.

---

## Repo layout

```
src/                  # models + data loaders
scripts/              # download / train / Windows launchers
reports/*.json        # experiment metrics (committed)
reports/EXPERIMENT_LOG.md
EXPLAIN_SIMPLE.md     # plain-language “why this matters”
STRATEGY.md           # continue-from-best training rule
```

`third_party/` clones (NICE / ATM upstream) are **not** committed — use their upstream repos.

---

## Citation / data

If you use THINGS-EEG2 or NICE ideas, cite the original authors:

- Gifford et al., *A large and rich EEG dataset for modeling human visual object recognition*, NeuroImage 2022  
- Song et al., *Decoding Natural Images from EEG for Object Recognition*, ICLR 2024  

This repo is an independent consumer-GPU reproduction / engineering log, not an official release of those projects.

---

## License

MIT (code in this repository). Dataset licenses remain with THINGS-EEG2 / upstream sources.
