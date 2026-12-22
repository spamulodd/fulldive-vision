# Research Framing — FullDive Vision Track

What this research is for, and how it differs from typical BCI benchmarks.

## Question we answer

Not “can AI read minds?” — too vague.

We answer a measurable engineering question:

> With **$0** and a **consumer PC**, how close can non-invasive EEG get to
> identifying *what someone saw* — and what does that imply for NerveGear-grade
> FullDive vision?

## Why this is useful

1. **Calibrated readiness, not hype.** Papers report top-1 on 200 images and stop.
   We keep that metric *and* map it onto a FullDive vision-read scorecard that
   explicitly says: even strong EEG retrieval ≠ immersive visual streaming.

2. **Reproducible on consumer hardware.** Most neural reconstruction demos assume
   A100-class GPUs and fMRI. Constraining the pipeline to a GTX 1660 SUPER 6GB
   keeps the bottleneck on signal processing and modeling rather than cloud spend.

3. **Attack one subsystem at a time.** Vision **Read** is a prerequisite for
   evaluating **Write**. If scalp EEG cannot reliably identify discrete objects
   under RSVP, high-bandwidth FullDive visual write-in remains much further away.

4. **Honest failure analysis.** We log *why* a run failed (overfit, SNR, model
   capacity) and what we change next — a live engineering log, not a cleaned
   final paper figure.

## How we differ from related work

| Typical paper | This project |
|---|---|
| Maximize accuracy on THINGS-EEG2 | Maximize accuracy **and** translate to FullDive readiness |
| Often heavy GPU / multi-subject SOTA chase | Consumer single-GPU constraint by design |
| Reconstruction demos look impressive but are semantic+diffusion priors | We separate: retrieval first (what EEG actually contains), generation later |
| One shot result | Iterative beat-the-baseline loop with changelogs |

## Progress vs Initial Target

- **Initial baseline (`sub-01`, 17-channel Conv1d):** top-1 **12.0%**, top-5 **29.5%**, median rank **16 / 200** (chance top-1 = **0.5%**).
- **Current champion (`sub-01`, 64-channel NICE TSConv + ViT-B/32):** top-1 **37.5%**, top-5 **72.5%**, top-10 **86.0%**, median rank **2 / 200** (**+25.5 pp** over baseline).
- **Next target:** test 250 Hz preprocessing, stronger projection/alignment recipes, and ATM/iTransformer encoders toward the ~50% top-1 band reported in heavier pipelines.
