"""
What this research is for — and how it differs from typical BCI papers.
"""

# Research framing (FullDive / NerveGear track)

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

2. **Reproducible on junk hardware.** Most reconstruction demos assume A100 +
   fMRI. We force the pipeline onto GTX 1660 SUPER 6GB so the bottleneck is
   science/signal, not cloud credits.

3. **Attack one FullDive subsystem.** Vision Read is a prerequisite for judging
   Write. If scalp EEG cannot even ID objects reliably under RSVP, microwave
   FullDive write fantasies are even further away.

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

## Current target

Beat **sub-01 baseline**: top-1 **12%**, top-5 **29.5%**, median rank **16/200**
(chance top-1 = 0.5%).
