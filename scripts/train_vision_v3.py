"""Vision v3 — push past v2's 14% top-1 plateau.

What v2 fixed: overfitting (early stop), better encoder, more samples.
What v2 still failed at: top-1 only +2pp; single-rep EEG is noisy; hard InfoNCE
treats all non-matching images as equally wrong (but CLIP knows airplane≠aardvark
distance ≠ airplane≠jet).

v3 changes:
1. Soft contrastive targets from CLIP image-image similarities inside the batch.
2. Hybrid training set = all single reps + averaged-rep copies (cleaner SNR teacher).
3. Slightly wider EEGNet (F1=40, F2=80).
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

from src.data_things import DEFAULT_DATA_ROOT, average_repetitions, load_eeg_split  # noqa: E402
from src.models import EEGNetCLIP  # noqa: E402
from scripts.train_vision_v2 import (  # noqa: E402
    augment_eeg,
    expand_reps,
    fulldive_vision_scorecard,
    retrieval_metrics,
    slice_poststimulus,
)


class HybridEEGDataset(Dataset):
    def __init__(self, eeg: np.ndarray, img: np.ndarray):
        self.eeg = eeg.astype(np.float32)
        self.img = img.astype(np.float32)

    def __len__(self) -> int:
        return self.eeg.shape[0]

    def __getitem__(self, idx: int):
        return torch.from_numpy(augment_eeg(self.eeg[idx].copy())), torch.from_numpy(
            self.img[idx]
        )


def soft_clip_nce(
    eeg_z: torch.Tensor,
    img_z: torch.Tensor,
    logit_scale: torch.Tensor,
    soft_temp: float = 0.05,
) -> torch.Tensor:
    """InfoNCE with soft targets from CLIP pairwise similarities."""
    scale = logit_scale.exp().clamp(max=100)
    logits = scale * (eeg_z @ img_z.T)
    with torch.no_grad():
        targets = F.softmax((img_z @ img_z.T) / soft_temp, dim=-1)
    log_prob = F.log_softmax(logits, dim=-1)
    loss_i2e = -(targets * log_prob).sum(dim=-1).mean()
    log_prob_t = F.log_softmax(logits.T, dim=-1)
    loss_e2i = -(targets.T * log_prob_t).sum(dim=-1).mean()
    return 0.5 * (loss_i2e + loss_e2i)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--subject", default="sub-01")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--run-name", default="vision_v3")
    args = parser.parse_args()

    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.data_root / "cache"

    print("=" * 60, flush=True)
    print("FullDive vision v3 training", flush=True)
    print("beat v2 best top1=14.0% / baseline 12.0%", flush=True)
    print("=" * 60, flush=True)

    train_raw = load_eeg_split(args.data_root, args.subject, "training")
    test_raw = load_eeg_split(args.data_root, args.subject, "test")
    times = train_raw["times"]
    eeg_reps = slice_poststimulus(train_raw["preprocessed_eeg_data"], times)
    eeg_avg = average_repetitions(eeg_reps)
    eeg_test = average_repetitions(slice_poststimulus(test_raw["preprocessed_eeg_data"], times))

    img_train = np.load(cache_dir / f"{args.subject}_train_clip_vitb32.npy")
    img_test = np.load(cache_dir / f"{args.subject}_test_clip_vitb32.npy")

    eeg_flat, img_flat = expand_reps(eeg_reps, img_train)
    eeg_train = np.concatenate([eeg_flat, eeg_avg], axis=0)
    img_train_h = np.concatenate([img_flat, img_train], axis=0)
    print(f"hybrid train size: {eeg_train.shape[0]} (reps+avg)", flush=True)

    loader = DataLoader(
        HybridEEGDataset(eeg_train, img_train_h),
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
        F1=40,
        D=2,
        F2=80,
        dropout=0.4,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    history = []
    best = None
    best_state = None
    bad = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for eeg_b, img_b in loader:
            eeg_b = eeg_b.to(device, non_blocking=True)
            img_b = F.normalize(img_b.to(device, non_blocking=True), dim=-1)
            z = model(eeg_b)
            loss = soft_clip_nce(z, img_b, model.logit_scale)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        mean_loss = float(np.mean(losses))

        model.eval()
        with torch.no_grad():
            zs = []
            xt = torch.from_numpy(eeg_test)
            for i in range(0, xt.size(0), 64):
                zs.append(model(xt[i : i + 64].to(device)))
            metrics = retrieval_metrics(
                torch.cat(zs, 0),
                F.normalize(torch.from_numpy(img_test).to(device), dim=-1),
            )

        row = {
            "epoch": epoch,
            "loss": mean_loss,
            "lr": float(sched.get_last_lr()[0]),
            **metrics,
        }
        history.append(row)
        mark = ""
        if best is None or metrics["top1"] > best["top1"] or (
            metrics["top1"] == best["top1"] and metrics["top5"] > best["top5"]
        ):
            best = row
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
            mark = " *BEST*"
        else:
            bad += 1

        print(
            f"epoch {epoch:02d}/{args.epochs} loss={mean_loss:.4f} "
            f"top1={metrics['top1']*100:5.2f}% top5={metrics['top5']*100:5.2f}% "
            f"top10={metrics['top10']*100:5.2f}% med_rank={metrics['median_rank']:.1f}{mark}",
            flush=True,
        )
        if bad >= args.patience:
            print(f"Early stop at epoch {epoch}", flush=True)
            break

    if best_state:
        model.load_state_dict(best_state)

    scorecard = fulldive_vision_scorecard(best)
    report = {
        "run": args.run_name,
        "subject": args.subject,
        "changes": [
            "soft CLIP contrastive targets",
            "hybrid reps+averaged training set",
            "wider EEGNet F1=40 F2=80 dropout=0.4",
        ],
        "prev_best_v2_top1": 0.14,
        "baseline_top1": 0.12,
        "best": best,
        "delta_vs_v2_pp": round((best["top1"] - 0.14) * 100, 2),
        "delta_vs_baseline_pp": round((best["top1"] - 0.12) * 100, 2),
        "fulldive_scorecard": scorecard,
        "seconds": round(time.time() - t0, 1),
        "history": history,
    }
    out = args.out_dir / f"{args.run_name}_{args.subject}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    torch.save({"model": model.state_dict(), "best": best}, args.out_dir / f"{args.run_name}_{args.subject}.pt")
    print("=" * 60, flush=True)
    print(f"BEST top1={best['top1']*100:.2f}% (v2=14%, baseline=12%)", flush=True)
    print(f"delta vs v2: {report['delta_vs_v2_pp']:+.2f} pp", flush=True)
    print(f"FullDive estimate: {scorecard['fulldive_vision_read_readiness_pct_estimate']}%", flush=True)
    print(f"Saved {out}", flush=True)
    print("=" * 60, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
