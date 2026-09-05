"""THINGS-EEG2 loaders for vision decoding."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_DATA_ROOT = Path(r"E:\fulldive-vision-data\things-eeg2")


def subject_eeg_dir(data_root: Path, subject: str = "sub-01") -> Path:
    # zip extracts to preprocessed/sub-01/sub-01/
    return data_root / "preprocessed" / subject / subject


def load_eeg_split(data_root: Path, subject: str, split: str) -> dict:
    path = subject_eeg_dir(data_root, subject) / f"preprocessed_eeg_{split}.npy"
    obj = np.load(path, allow_pickle=True)
    data = obj.item() if getattr(obj, "dtype", None) == object or obj.shape == () else obj
    assert isinstance(data, dict)
    return data


def average_repetitions(eeg: np.ndarray) -> np.ndarray:
    """(n_images, n_reps, n_ch, n_times) -> (n_images, n_ch, n_times)."""
    return eeg.mean(axis=1).astype(np.float32)


def list_images_sorted(images_root: Path, split: str) -> list[Path]:
    """Return image paths aligned with EEG condition order.

    THINGS-EEG2 training: 1654 concepts × 10 images = 16540 paths.
    Test: 200 concepts × 1 image = 200 paths.
    Order = sorted concept folders, then sorted filenames within each folder.
    """
    base = images_root / f"{split}_images" / f"{split}_images"
    folders = sorted([p for p in base.iterdir() if p.is_dir()])
    paths: list[Path] = []
    for folder in folders:
        imgs = sorted(
            [
                p
                for p in folder.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ]
        )
        if not imgs:
            raise FileNotFoundError(f"No images in {folder}")
        paths.extend(imgs)
    return paths


def load_rgb(path: Path, size: int = 224) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr
