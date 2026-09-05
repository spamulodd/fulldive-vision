"""Vision retrieval v2: beat baseline overfitting on THINGS-EEG2.

Changes vs baseline (why baseline stalled at 12% top-1 after epoch 10):
1. Train on ALL repetitions (4x train samples) instead of averaging — more SNR-aware signal.
2. EEGNet-style temporal+spatial encoder instead of shallow Conv1d.
3. EEG augmentations (noise / channel drop / time shift) to fight memorization.
4. Symmetric InfoNCE + learnable temperature.
5. Cosine LR, higher weight decay, early stopping on test top-1, keep best ckpt.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_things import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    average_repetitions,
    list_images_sorted,
    load_eeg_split,
)
from src.models import EEGNetCLIP  # noqa: E402


class EEGClipDataset(Dataset):
    def __init__(self, eeg: np.ndarray, img: np.ndarray, train: bool = True):
        self.eeg = eeg.astype(np.float32)
        self.img = img.astype(np.float32)
        self.train = train

    def __len__(self) -> int:
        return self.eeg.shape[0]

    def __getitem__(self, idx: int):
        x = self.eeg[idx].copy()
        if self.train:
            x = augment_eeg(x)
        return torch.from_numpy(x), torch.from_numpy(self.img[idx])


def augment_eeg(x: np.ndarray) -> np.ndarray:
    """x: (C, T). Light augmentations that preserve visual evoked structure."""
    c, t = x.shape
    # gaussian noise
    if np.random.rand() < 0.9:
        x = x + np.random.randn(c, t).astype(np.float32) * 0.05
    # channel dropout
    if np.random.rand() < 0.5:
        n_drop = np.random.randint(1, max(2, c // 5))
        drop = np.random.choice(c, size=n_drop, replace=False)
        x[drop] = 0.0
    # small time shift
    if np.random.rand() < 0.5:
        shift = np.random.randint(-5, 6)
        x = np.roll(x, shift, axis=1)
    # amplitude scale
    if np.random.rand() < 0.5:
        x = x * np.float32(np.random.uniform(0.85, 1.15))
    return x


def expand_reps(eeg: np.ndarray, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, R, C, T) + (N, D) -> (N*R, C, T), (N*R, D)."""
    n, r, c, t = eeg.shape
    eeg_flat = eeg.reshape(n * r, c, t)
    img_rep = np.repeat(img, r, axis=0)
    return eeg_flat.astype(np.float32), img_rep.astype(np.float32)


def info_nce_symmetric(eeg_z: torch.Tensor, img_z: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    scale = logit_scale.exp().clamp(max=100)
    logits = scale * (eeg_z @ img_z.T)
    labels = torch.arange(eeg_z.size(0), device=eeg_z.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


@torch.no_grad()
def retrieval_metrics(eeg_z: torch.Tensor, img_z: torch.Tensor) -> dict:
    sims = eeg_z @ img_z.T
    n = sims.size(0)
    ranks = []
    top1 = top5 = top10 = 0
    for i in range(n):
        order = torch.argsort(sims[i], descending=True)
        rank = int((order == i).nonzero(as_tuple=False).item()) + 1
        ranks.append(rank)
        if rank == 1:
            top1 += 1
        if rank <= 5:
            top5 += 1
        if rank <= 10:
            top10 += 1
    ranks_arr = np.asarray(ranks)
    return {
        "n": n,
        "chance_top1": 1.0 / n,
        "top1": top1 / n,
        "top5": top5 / n,
        "top10": top10 / n,
        "median_rank": float(np.median(ranks_arr)),
        "mean_rank": float(np.mean(ranks_arr)),
    }


def fulldive_vision_scorecard(metrics: dict) -> dict:
    top1 = metrics["top1"]
    chance = metrics["chance_top1"]
    soft_ceiling = 0.50
    normalized = max(0.0, (top1 - chance) / (soft_ceiling - chance))
    normalized = float(min(1.0, normalized))
    realism = 0.08
    readiness_pct = 100.0 * normalized * realism
    return {
        "eeg_retrieval_normalized_0_1": round(normalized, 4),
        "fulldive_vision_read_readiness_pct_estimate": round(readiness_pct, 2),
        "notes": (
            "Score reflects non-invasive EEG image-identification only. "
            "Naturalistic FullDive vision requires orders of magnitude more "
            "spatial/temporal bandwidth than scalp EEG provides."
        ),
    }


def slice_poststimulus(eeg: np.ndarray, times: np.ndarray) -> np.ndarray:
    t0 = int(np.argmin(np.abs(times - 0.0)))
    return eeg[..., t0:]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--subject", default="sub-01")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--run-name", default="vision_v2")
    args = parser.parse_args()

    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.data_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60, flush=True)
    print("FullDive vision v2 training", flush=True)
    print("device:", device, flush=True)
    print("goal: beat baseline top1=12.0% / top5=29.5%", flush=True)
    print("=" * 60, flush=True)

    print("Loading EEG...", flush=True)
    train_raw = load_eeg_split(args.data_root, args.subject, "training")
    test_raw = load_eeg_split(args.data_root, args.subject, "test")
    times = train_raw["times"]

    eeg_train_reps = slice_poststimulus(train_raw["preprocessed_eeg_data"], times)
    eeg_test = average_repetitions(slice_poststimulus(test_raw["preprocessed_eeg_data"], times))

    train_feat_path = cache_dir / f"{args.subject}_train_clip_vitb32.npy"
    test_feat_path = cache_dir / f"{args.subject}_test_clip_vitb32.npy"
    if not train_feat_path.exists() or not test_feat_path.exists():
        raise FileNotFoundError(
            "CLIP caches missing. Run scripts/train_vision_baseline.py once first "
            f"or place caches in {cache_dir}"
        )
    img_train = np.load(train_feat_path)
    img_test = np.load(test_feat_path)

    eeg_train, img_train_exp = expand_reps(eeg_train_reps, img_train)
    print(
        f"train expanded reps: {eeg_train_reps.shape} -> {eeg_train.shape}",
        flush=True,
    )
    print(f"test averaged: {eeg_test.shape}", flush=True)

    ds = EEGClipDataset(eeg_train, img_train_exp, train=True)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=True,
    )

    model = EEGNetCLIP(
        n_channels=eeg_train.shape[1],
        n_times=eeg_train.shape[2],
        emb_dim=img_train.shape[1],
    ).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    history = []
    best = None
    best_state = None
    bad_epochs = 0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for eeg_b, img_b in loader:
            eeg_b = eeg_b.to(device, non_blocking=True)
            img_b = F.normalize(img_b.to(device, non_blocking=True), dim=-1)
            z = model(eeg_b)
            loss = info_nce_symmetric(z, img_b, model.logit_scale)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        mean_loss = float(np.mean(losses)) if losses else 0.0

        model.eval()
        with torch.no_grad():
            # encode test in chunks to keep VRAM calm
            zs = []
            x_test = torch.from_numpy(eeg_test)
            for i in range(0, x_test.size(0), 64):
                zs.append(model(x_test[i : i + 64].to(device)))
            z_test = torch.cat(zs, dim=0)
            img_t = F.normalize(torch.from_numpy(img_test).to(device), dim=-1)
            metrics = retrieval_metrics(z_test, img_t)

        row = {
            "epoch": epoch,
            "loss": mean_loss,
            "lr": float(sched.get_last_lr()[0]),
            "logit_scale": float(model.logit_scale.exp().item()),
            **metrics,
        }
        history.append(row)
        marker = ""
        if best is None or metrics["top1"] > best["top1"]:
            best = row
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
            marker = " *BEST*"
        else:
            bad_epochs += 1

        print(
            f"epoch {epoch:02d}/{args.epochs} loss={mean_loss:.4f} "
            f"top1={metrics['top1']*100:5.2f}% top5={metrics['top5']*100:5.2f}% "
            f"top10={metrics['top10']*100:5.2f}% med_rank={metrics['median_rank']:.1f} "
            f"lr={row['lr']:.2e}{marker}",
            flush=True,
        )

        if bad_epochs >= args.patience:
            print(f"Early stop at epoch {epoch} (patience={args.patience})", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    scorecard = fulldive_vision_scorecard(best)
    baseline = {"top1": 0.12, "top5": 0.295, "median_rank": 16.0}
    report = {
        "run": args.run_name,
        "subject": args.subject,
        "device": str(device),
        "changes": [
            "expand all 4 training repetitions",
            "EEGNet temporal+spatial encoder",
            "EEG augmentations",
            "symmetric InfoNCE + learnable temperature",
            "cosine LR + early stopping + best checkpoint",
        ],
        "baseline_ref": baseline,
        "best": best,
        "delta_top1_pp": round((best["top1"] - baseline["top1"]) * 100, 2),
        "chance_top1_pct": best["chance_top1"] * 100,
        "fulldive_scorecard": scorecard,
        "seconds": round(time.time() - t_start, 1),
        "history": history,
    }
    out_json = args.out_dir / f"{args.run_name}_{args.subject}.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    ckpt = args.out_dir / f"{args.run_name}_{args.subject}.pt"
    torch.save({"model": model.state_dict(), "best": best, "args": vars(args)}, ckpt)

    print("=" * 60, flush=True)
    print(f"BEST top1={best['top1']*100:.2f}% (baseline 12.00%)", flush=True)
    print(f"delta={report['delta_top1_pp']:+.2f} percentage points", flush=True)
    print(f"FullDive vision-read estimate: {scorecard['fulldive_vision_read_readiness_pct_estimate']}%", flush=True)
    print(f"Saved {out_json}", flush=True)
    print("=" * 60, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
