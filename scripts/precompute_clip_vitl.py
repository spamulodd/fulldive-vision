"""Precompute CLIP ViT-L features with VRAM-safe settings (run before training if needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_sota_nice import ensure_clip_features  # noqa: E402


def main() -> int:
    data_root = Path(r"E:\fulldive-vision-data\things-eeg2")
    cache = data_root / "cache"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        print("vram", torch.cuda.memory_allocated() // 1024**2, "MB alloc", flush=True)
    train, test = ensure_clip_features(
        cache,
        data_root / "images",
        "shared",
        "ViT-L-14",
        "openai",
        device,
    )
    print("ok", train.shape, test.shape, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
