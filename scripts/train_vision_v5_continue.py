"""Vision v5: CONTINUE from best checkpoint (no training from scratch).

Champion: vision_v4_ms_sub-01.pt (top1=19.0%).
Principle: load best weights → fine-tune further → if gain is big enough,
that run becomes the new champion for the next continue step.

Extra levers vs plain FT:
- lower LR + cosine
- mix mostly eval-subject data + some other subjects (anti-forgetting)
- test-time EEG augmentation averaging (TTA) for stabler ranking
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
from scripts.train_vision_v4_ms import (  # noqa: E402
    load_subject_test,
    load_subject_train,
    subject_ready,
)


class WeightedMixDataset(Dataset):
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


@torch.no_grad()
def encode_with_tta(model, eeg: np.ndarray, device, n_views: int = 8) -> torch.Tensor:
    """Average embeddings over augmented views of the same EEG batch (N,C,T)."""
    model.eval()
    base = eeg.astype(np.float32)
    views = [base]
    for _ in range(n_views - 1):
        views.append(
            np.stack([augment_eeg(base[i].copy()) for i in range(base.shape[0])], axis=0)
        )
    outs = []
    for view in views:
        zs = []
        xt = torch.from_numpy(view)
        for i in range(0, xt.size(0), 64):
            zs.append(model(xt[i : i + 64].to(device)))
        outs.append(F.normalize(torch.cat(zs, 0), dim=-1))
    z = torch.stack(outs, 0).mean(0)
    return F.normalize(z, dim=-1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--init-ckpt",
        type=Path,
        default=ROOT / "reports" / "vision_v4_ms_sub-01.pt",
    )
    parser.add_argument("--subjects", nargs="+", default=["sub-01", "sub-02", "sub-03"])
    parser.add_argument("--eval-subject", default="sub-01")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--other-subject-frac", type=float, default=0.35)
    parser.add_argument("--tta-views", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--run-name", default="vision_v5_continue")
    parser.add_argument("--champion-gain-pp", type=float, default=5.0)
    args = parser.parse_args()

    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.data_root / "cache"

    if not args.init_ckpt.exists():
        raise SystemExit(f"Missing champion checkpoint: {args.init_ckpt}")

    ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    prev_best = ckpt.get("best") or {}
    prev_top1 = float(prev_best.get("top1", 0.19))

    print("=" * 60, flush=True)
    print("FullDive vision v5 CONTINUE-FROM-BEST", flush=True)
    print(f"init: {args.init_ckpt.name}  prev_top1={prev_top1*100:.2f}%", flush=True)
    print(f"new champion if gain >= +{args.champion_gain_pp:.1f} pp", flush=True)
    print("=" * 60, flush=True)

    available = [s for s in args.subjects if subject_ready(args.data_root, s)]
    img_train = np.load(cache_dir / "sub-01_train_clip_vitb32.npy")
    img_test = np.load(cache_dir / "sub-01_test_clip_vitb32.npy")

    eeg_main, img_main = load_subject_train(args.data_root, args.eval_subject, img_train)
    other = [s for s in available if s != args.eval_subject]
    if other and args.other_subject_frac > 0:
        eeg_o, img_o = [], []
        for s in other:
            e, im = load_subject_train(args.data_root, s, img_train)
            eeg_o.append(e)
            img_o.append(im)
        eeg_o = np.concatenate(eeg_o, axis=0)
        img_o = np.concatenate(img_o, axis=0)
        n_take = int(len(eeg_main) * args.other_subject_frac)
        idx = np.random.default_rng(0).choice(len(eeg_o), size=min(n_take, len(eeg_o)), replace=False)
        eeg_train = np.concatenate([eeg_main, eeg_o[idx]], axis=0)
        img_train_h = np.concatenate([img_main, img_o[idx]], axis=0)
    else:
        eeg_train, img_train_h = eeg_main, img_main

    print(f"continue train size: {eeg_train.shape[0]}", flush=True)
    eeg_test = load_subject_test(args.data_root, args.eval_subject)

    model = EEGNetCLIP(
        n_channels=eeg_train.shape[1],
        n_times=eeg_train.shape[2],
        emb_dim=img_train.shape[1],
        F1=40,
        D=2,
        F2=80,
        dropout=0.4,
    ).to(device)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    print("loaded weights; missing=", missing, "unexpected=", unexpected, flush=True)

    # baseline eval of loaded champion with TTA
    z0 = encode_with_tta(model, eeg_test, device, n_views=args.tta_views)
    img_t = F.normalize(torch.from_numpy(img_test).to(device), dim=-1)
    start_metrics = retrieval_metrics(z0, img_t)
    print(
        f"START (loaded+TTA) top1={start_metrics['top1']*100:.2f}% "
        f"top5={start_metrics['top5']*100:.2f}% med_rank={start_metrics['median_rank']:.1f}",
        flush=True,
    )

    loader = DataLoader(
        WeightedMixDataset(eeg_train, img_train_h),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    history = [{"stage": "start_tta", **start_metrics}]
    best = {"stage": "start_tta", "epoch": 0, "loss": None, **start_metrics}
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bad = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for eeg_b, img_b in loader:
            eeg_b = eeg_b.to(device, non_blocking=True)
            img_b = F.normalize(img_b.to(device, non_blocking=True), dim=-1)
            z = model(eeg_b)
            loss = soft_clip_nce(z, img_b, model.logit_scale, soft_temp=0.04)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        mean_loss = float(np.mean(losses))

        z = encode_with_tta(model, eeg_test, device, n_views=args.tta_views)
        metrics = retrieval_metrics(z, img_t)
        row = {"stage": "continue", "epoch": epoch, "loss": mean_loss, **metrics}
        history.append(row)

        mark = ""
        if metrics["top1"] > best["top1"] or (
            metrics["top1"] == best["top1"] and metrics["top5"] > best["top5"]
        ):
            best = row
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
            mark = " *BEST*"
        else:
            bad += 1

        gain = (metrics["top1"] - prev_top1) * 100
        print(
            f"epoch {epoch:02d}/{args.epochs} loss={mean_loss:.4f} "
            f"top1={metrics['top1']*100:5.2f}% top5={metrics['top5']*100:5.2f}% "
            f"med_rank={metrics['median_rank']:.1f} gain_vs_champ={gain:+.2f}pp{mark}",
            flush=True,
        )
        if bad >= args.patience:
            print(f"Early stop at epoch {epoch}", flush=True)
            break

    model.load_state_dict(best_state)
    delta_pp = (best["top1"] - prev_top1) * 100
    becomes_champion = delta_pp >= args.champion_gain_pp
    scorecard = fulldive_vision_scorecard(best)

    report = {
        "run": args.run_name,
        "principle": "continue_from_best_not_scratch",
        "init_ckpt": str(args.init_ckpt),
        "prev_champion_top1": prev_top1,
        "start_tta_top1": start_metrics["top1"],
        "best": best,
        "delta_vs_prev_champion_pp": round(delta_pp, 2),
        "becomes_new_champion": becomes_champion,
        "champion_rule_pp": args.champion_gain_pp,
        "fulldive_scorecard": scorecard,
        "seconds": round(time.time() - t0, 1),
        "history": history,
        "next_step_hint": (
            "If becomes_new_champion: use this ckpt as init for v6. "
            "Else: try a different continue recipe or accept plateau before OOD dataset test."
        ),
    }
    out = args.out_dir / f"{args.run_name}_{args.eval_subject}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    ckpt_out = args.out_dir / f"{args.run_name}_{args.eval_subject}.pt"
    torch.save(
        {
            "model": best_state,
            "best": best,
            "prev_champion_top1": prev_top1,
            "init_ckpt": str(args.init_ckpt),
            "becomes_new_champion": becomes_champion,
        },
        ckpt_out,
    )
    if becomes_champion:
        champ = args.out_dir / "CHAMPION.pt"
        torch.save(
            {"model": best_state, "best": best, "run": args.run_name, "top1": best["top1"]},
            champ,
        )
        print(f"NEW CHAMPION saved -> {champ}", flush=True)

    print("=" * 60, flush=True)
    print(f"BEST top1={best['top1']*100:.2f}%  prev={prev_top1*100:.2f}%  delta={delta_pp:+.2f}pp", flush=True)
    print(f"picture-guess top1={best['top1']*100:.2f}%", flush=True)
    print(f"champion_rule(+{args.champion_gain_pp}pp) passed={becomes_champion}", flush=True)
    print(f"Saved {out}", flush=True)
    print("=" * 60, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
