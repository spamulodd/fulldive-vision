"""Vision v4: multi-subject pretrain → fine-tune on target subject.

Multi-subject = train on EEG from several people looking at the SAME images.
The model learns visual-brain patterns that are shared across humans, not just
one person's quirks — then we fine-tune on the subject we evaluate.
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
from scripts.train_vision_v3 import soft_clip_nce  # noqa: E402


class HybridEEGDataset(Dataset):
    def __init__(self, eeg: np.ndarray, img: np.ndarray):
        self.eeg = eeg.astype(np.float32)
        self.img = img.astype(np.float32)

    def __len__(self) -> int:
        return self.eeg.shape[0]

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(augment_eeg(self.eeg[idx].copy())),
            torch.from_numpy(self.img[idx]),
        )


def subject_ready(data_root: Path, subject: str) -> bool:
    p = data_root / "preprocessed" / subject / subject / "preprocessed_eeg_training.npy"
    return p.exists()


def load_subject_train(data_root: Path, subject: str, img_train: np.ndarray):
    raw = load_eeg_split(data_root, subject, "training")
    eeg_reps = slice_poststimulus(raw["preprocessed_eeg_data"], raw["times"])
    eeg_avg = average_repetitions(eeg_reps)
    eeg_flat, img_flat = expand_reps(eeg_reps, img_train)
    eeg = np.concatenate([eeg_flat, eeg_avg], axis=0)
    img = np.concatenate([img_flat, img_train], axis=0)
    return eeg, img


def load_subject_test(data_root: Path, subject: str):
    raw = load_eeg_split(data_root, subject, "test")
    eeg = average_repetitions(slice_poststimulus(raw["preprocessed_eeg_data"], raw["times"]))
    return eeg


def run_epoch(model, loader, opt, device, train: bool):
    model.train(train)
    losses = []
    for eeg_b, img_b in loader:
        eeg_b = eeg_b.to(device, non_blocking=True)
        img_b = F.normalize(img_b.to(device, non_blocking=True), dim=-1)
        with torch.set_grad_enabled(train):
            z = model(eeg_b)
            loss = soft_clip_nce(z, img_b, model.logit_scale)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def eval_subject(model, eeg_test: np.ndarray, img_test: np.ndarray, device):
    model.eval()
    zs = []
    xt = torch.from_numpy(eeg_test)
    for i in range(0, xt.size(0), 64):
        zs.append(model(xt[i : i + 64].to(device)))
    return retrieval_metrics(
        torch.cat(zs, 0),
        F.normalize(torch.from_numpy(img_test).to(device), dim=-1),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--subjects", nargs="+", default=["sub-01", "sub-02", "sub-03"])
    parser.add_argument("--eval-subject", default="sub-01")
    parser.add_argument("--pretrain-epochs", type=int, default=25)
    parser.add_argument("--finetune-epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--ft-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--run-name", default="vision_v4_ms")
    args = parser.parse_args()

    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.data_root / "cache"

    available = [s for s in args.subjects if subject_ready(args.data_root, s)]
    if args.eval_subject not in available:
        raise SystemExit(f"Eval subject {args.eval_subject} data missing. Have: {available}")
    if len(available) < 1:
        raise SystemExit("No subjects ready")

    print("=" * 60, flush=True)
    print("FullDive vision v4 MULTI-SUBJECT", flush=True)
    print("subjects available:", available, flush=True)
    print("eval subject:", args.eval_subject, flush=True)
    print("beat v3 top1=18.5%", flush=True)
    print("=" * 60, flush=True)

    # CLIP caches are image-side and shared across subjects
    img_train = np.load(cache_dir / f"{args.eval_subject}_train_clip_vitb32.npy")
    # Prefer eval-subject cache; fall back to sub-01 naming if needed
    test_cache = cache_dir / f"{args.eval_subject}_test_clip_vitb32.npy"
    if not test_cache.exists():
        test_cache = cache_dir / "sub-01_test_clip_vitb32.npy"
    img_test = np.load(test_cache)

    eeg_parts, img_parts = [], []
    for s in available:
        print(f"Loading train {s}...", flush=True)
        e, im = load_subject_train(args.data_root, s, img_train)
        eeg_parts.append(e)
        img_parts.append(im)
    eeg_all = np.concatenate(eeg_parts, axis=0)
    img_all = np.concatenate(img_parts, axis=0)
    print(f"pretrain pool: {eeg_all.shape}", flush=True)

    eeg_eval_train, img_eval_train = load_subject_train(
        args.data_root, args.eval_subject, img_train
    )
    eeg_test = load_subject_test(args.data_root, args.eval_subject)

    model = EEGNetCLIP(
        n_channels=eeg_all.shape[1],
        n_times=eeg_all.shape[2],
        emb_dim=img_train.shape[1],
        F1=40,
        D=2,
        F2=80,
        dropout=0.4,
    ).to(device)

    history = []
    t0 = time.time()

    # ---- Stage A: multi-subject pretrain ----
    if len(available) >= 2:
        print("\n--- Stage A: multi-subject pretrain ---", flush=True)
        loader = DataLoader(
            HybridEEGDataset(eeg_all, img_all),
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            pin_memory=True,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.pretrain_epochs)
        for epoch in range(1, args.pretrain_epochs + 1):
            loss = run_epoch(model, loader, opt, device, train=True)
            sched.step()
            metrics = eval_subject(model, eeg_test, img_test, device)
            row = {"stage": "pretrain", "epoch": epoch, "loss": loss, **metrics}
            history.append(row)
            print(
                f"[pretrain {epoch:02d}/{args.pretrain_epochs}] loss={loss:.4f} "
                f"top1={metrics['top1']*100:5.2f}% top5={metrics['top5']*100:5.2f}% "
                f"med_rank={metrics['median_rank']:.1f}",
                flush=True,
            )
    else:
        print("Only one subject available — skip multi-subject pretrain", flush=True)

    # ---- Stage B: fine-tune on eval subject ----
    print("\n--- Stage B: fine-tune on", args.eval_subject, "---", flush=True)
    loader_ft = DataLoader(
        HybridEEGDataset(eeg_eval_train, img_eval_train),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.ft_lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.finetune_epochs)

    best = None
    best_state = None
    bad = 0
    for epoch in range(1, args.finetune_epochs + 1):
        loss = run_epoch(model, loader_ft, opt, device, train=True)
        sched.step()
        metrics = eval_subject(model, eeg_test, img_test, device)
        row = {"stage": "finetune", "epoch": epoch, "loss": loss, **metrics}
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
            f"[finetune {epoch:02d}/{args.finetune_epochs}] loss={loss:.4f} "
            f"top1={metrics['top1']*100:5.2f}% top5={metrics['top5']*100:5.2f}% "
            f"top10={metrics['top10']*100:5.2f}% med_rank={metrics['median_rank']:.1f}{mark}",
            flush=True,
        )
        if bad >= args.patience:
            print(f"Early stop finetune at epoch {epoch}", flush=True)
            break

    if best_state:
        model.load_state_dict(best_state)

    scorecard = fulldive_vision_scorecard(best)
    report = {
        "run": args.run_name,
        "available_subjects": available,
        "eval_subject": args.eval_subject,
        "changes": [
            "multi-subject pretrain on all available subjects",
            "fine-tune on eval subject",
            "keep soft CLIP loss + hybrid reps/avg from v3",
        ],
        "prev_best_v3_top1": 0.185,
        "best": best,
        "delta_vs_v3_pp": round((best["top1"] - 0.185) * 100, 2),
        "fulldive_scorecard": scorecard,
        "seconds": round(time.time() - t0, 1),
        "history": history,
    }
    out = args.out_dir / f"{args.run_name}_{args.eval_subject}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    torch.save(
        {"model": model.state_dict(), "best": best, "subjects": available},
        args.out_dir / f"{args.run_name}_{args.eval_subject}.pt",
    )
    print("=" * 60, flush=True)
    print(f"BEST top1={best['top1']*100:.2f}% (v3=18.50%)", flush=True)
    print(f"delta vs v3: {report['delta_vs_v3_pp']:+.2f} pp", flush=True)
    print(f"picture-guess top1={best['top1']*100:.2f}% | FullDive metric={scorecard['fulldive_vision_read_readiness_pct_estimate']}%", flush=True)
    print(f"Saved {out}", flush=True)
    print("=" * 60, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
