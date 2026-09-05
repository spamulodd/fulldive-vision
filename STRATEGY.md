# Training strategy we agreed on

1. Keep a **champion** checkpoint (best picture-guess top-1 so far).
2. Next run = **load champion weights** and continue (fine-tune), do not restart randomly.
3. If a run gains enough (target ≥ +5 percentage points top-1), it becomes the new champion.
4. Repeat.
5. Later: freeze/test the champion on a **new dataset** (other people / other images),
   then fine-tune there to measure real generalization.

This is standard transfer / continual improvement.

Important reality check: “until 100% top-1” is the *direction*, not a promise.
On non-invasive EEG, the physical noise ceiling may stop us earlier. The method
stays the same; the ceiling is what we are measuring.
