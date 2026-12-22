# Plain-Language Overview: EEG-to-Image Retrieval

## Two Metrics That Are Easy to Confuse

1. **Image retrieval accuracy (`top-1` / `top-5`)**  
   Given a short window of scalp EEG recorded while a subject viewed an image, the model ranks 200 unseen candidate images and predicts which one was shown.  
   Current best result (**NICE v1, 64-channel, ViT-B/32**): **37.5% top-1**, **72.5% top-5**, **86.0% top-10**, **median rank 2 / 200** (random chance is 0.5% top-1 / 2.5% top-5).  
   This directly measures *how accurately the model decodes what the subject saw*.

2. **FullDive vision-read readiness estimate (~6.0%)**  
   A deliberately conservative engineering heuristic that maps discrete 200-way image identification onto a hypothetical continuous, immersive visual interface.  
   It stays in the single digits because identifying 1 static image out of 200 is orders of magnitude simpler than reconstructing naturalistic, high-frame-rate vision.

## How This Moves Brain-to-Image Research Forward

The decoding pipeline follows four stages:

```text
image on screen
    -> visual cortex response
    -> scalp EEG recording (non-invasive sensors)
    -> neural encoder mapping EEG -> semantic image space (CLIP)
```

This repository trains the **EEG-to-CLIP translator**. Higher `top-1` / `top-5` retrieval indicates that the encoder extracts more reliable semantic structure from noisy scalp recordings.

This is **Read** (decoding visual stimuli), not **Write** (sensory stimulation) and not a complete immersive BCI system. Reliable signal reading is a prerequisite before evaluating any higher-level visual interface.

## What Multi-Subject Training Means

- **Subject** = one participant in the dataset (`sub-01`, `sub-02`, `sub-03`, ...).
- **Multi-subject training** = train a shared encoder across several participants on the same image set:
  - each participant has individual skull geometry, sensor noise, and EEG variance;
  - pooling subjects encourages representations tied to *shared visual semantics* rather than single-subject artifacts;
  - the encoder is then evaluated (and optionally fine-tuned) on the target subject.

In this repo, multi-subject pretraining yielded a small gain on the 17-channel EEGNet track (`v3` 18.5% -> `v4` 19.0% top-1), while switching to the 64-channel NICE TSConv architecture produced the decisive jump to **37.5% top-1**.
