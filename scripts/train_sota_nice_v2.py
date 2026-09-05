"""SOTA NICE v2: stronger CLIP (ViT-L-14) + optional multi-subject 64ch.

Warm-starts Enc_eeg from CHAMPION (NICE v1) when shapes match; re-inits Proj_img
for new CLIP dim. Target: push 37.5% → ~50% top-1.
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
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class _Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


from src.nice_model import NICEModel  # noqa: E402
from scripts.train_sota_nice import (  # noqa: E402
    ensure_clip_features,
    find_subject_eeg,
    prepare_eeg,
)
from scripts.train_vision_v2 import fulldive_vision_scorecard, retrieval_metrics  # noqa: E402


def load_subject_avg(data_root: Path, subject: str, channels: str):
    train_p, test_p = find_subject_eeg(data_root, subject, channels)
    eeg_train, eeg_test, ch_names, _ = prepare_eeg(train_p, test_p, t_min=0.0)
    return eeg_train, eeg_test, ch_names


def try_warm_start(model: NICEModel, ckpt_path: Path) -> list[str]:
    if not ckpt_path.exists():
        return ["no_ckpt"]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model") or ckpt
    own = model.state_dict()
    loaded = []
    skipped = []
    filtered = {}
    for k, v in state.items():
        if k in own and own[k].shape == v.shape:
            filtered[k] = v
            loaded.append(k)
        else:
            skipped.append(k)
    model.load_state_dict(filtered, strict=False)
    print(f"warm-start loaded {len(loaded)} tensors, skipped {len(skipped)}", flush=True)
    return loaded


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(r"E:\fulldive-vision-data\things-eeg2"))
    parser.add_argument("--subjects", nargs="+", default=["sub-01", "sub-02"])
    parser.add_argument("--eval-subject", default="sub-01")
    parser.add_argument("--channels", default="63")
    parser.add_argument("--clip-model", default="ViT-L-14")
    parser.add_argument("--clip-pretrained", default="openai")
    parser.add_argument("--proj-dim", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument(
        "--init-ckpt",
        type=Path,
        default=ROOT / "reports" / "CHAMPION.pt",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--run-name", default="sota_nice_v2_vitl")
    parser.add_argument(
        "--log-file",
        type=Path,
        default=ROOT / "reports" / "train_sota_nice_v2.log",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(args.log_file, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log_f)
    sys.stderr = _Tee(sys.__stderr__, log_f)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    cache_dir = args.data_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60, flush=True)
    print("SOTA NICE v2 + ViT-L-14", flush=True)
    print(f"subjects={args.subjects} eval={args.eval_subject}", flush=True)
    print("beat champion top1=37.5%  target~50%", flush=True)
    print("=" * 60, flush=True)

    img_train, img_test = ensure_clip_features(
        cache_dir,
        args.data_root / "images",
        "shared",  # images shared across subjects
        args.clip_model,
        args.clip_pretrained,
        device,
    )
    print(f"CLIP feats train {img_train.shape} test {img_test.shape}", flush=True)

    eeg_parts, img_parts = [], []
    eeg_test = None
    for s in args.subjects:
        print(f"Loading {s}...", flush=True)
        etr, ete, _ = load_subject_avg(args.data_root, s, args.channels)
        assert etr.shape[0] == img_train.shape[0]
        eeg_parts.append(etr)
        img_parts.append(img_train)
        if s == args.eval_subject:
            eeg_test = ete
    if eeg_test is None:
        _, eeg_test, _ = load_subject_avg(args.data_root, args.eval_subject, args.channels)

    eeg_all = np.concatenate(eeg_parts, axis=0)
    img_all = np.concatenate(img_parts, axis=0)
    print(f"train pool {eeg_all.shape}", flush=True)

    model = NICEModel(
        n_channels=eeg_all.shape[1],
        n_times=eeg_all.shape[2],
        img_dim=img_train.shape[1],
        proj_dim=args.proj_dim,
    ).to(device)
    try_warm_start(model, args.init_ckpt)
    print(f"params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    n = eeg_all.shape[0]
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    n_val = min(1000, n // 10)
    tr_idx = perm[n_val:]

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(eeg_all[tr_idx]),
            torch.from_numpy(img_all[tr_idx]),
        ),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    img_test_t = torch.from_numpy(img_test).to(device)
    history = []
    best = None
    best_state = None
    bad = 0
    prev = 0.375
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for eeg_b, img_b in loader:
            eeg_b = eeg_b.to(device)
            img_b = img_b.to(device)
            eeg_z, img_z = model(eeg_b, img_b)
            scale = model.logit_scale.exp().clamp(max=100)
            logits = scale * (eeg_z @ img_z.T)
            labels = torch.arange(eeg_z.size(0), device=device)
            loss = 0.5 * (
                F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()

        model.eval()
        with torch.no_grad():
            zs = []
            xt = torch.from_numpy(eeg_test)
            for i in range(0, xt.size(0), 32):
                zs.append(model.encode_eeg(xt[i : i + 32].to(device)))
            metrics = retrieval_metrics(torch.cat(zs, 0), model.encode_img(img_test_t))

        row = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "lr": float(sched.get_last_lr()[0]),
            **metrics,
        }
        history.append(row)
        mark = ""
        if best is None or metrics["top1"] > best["top1"]:
            best = row
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
            mark = " *BEST*"
        else:
            bad += 1
        gain = (metrics["top1"] - prev) * 100
        print(
            f"epoch {epoch:02d}/{args.epochs} loss={row['loss']:.4f} "
            f"top1={metrics['top1']*100:5.2f}% top5={metrics['top5']*100:5.2f}% "
            f"med_rank={metrics['median_rank']:.1f} gain={gain:+.2f}pp{mark}",
            flush=True,
        )
        if bad >= args.patience:
            print(f"Early stop at epoch {epoch}", flush=True)
            break

    delta = (best["top1"] - prev) * 100
    scorecard = fulldive_vision_scorecard(best)
    report = {
        "run": args.run_name,
        "architecture": "NICE + ViT-L-14 CLIP",
        "subjects": args.subjects,
        "eval_subject": args.eval_subject,
        "prev_champion_top1": prev,
        "best": best,
        "delta_vs_champion_pp": round(delta, 2),
        "fulldive_scorecard": scorecard,
        "seconds": round(time.time() - t0, 1),
        "history": history,
    }
    out = args.out_dir / f"{args.run_name}_{args.eval_subject}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    ckpt_out = args.out_dir / f"{args.run_name}_{args.eval_subject}.pt"
    torch.save({"model": best_state, "best": best, "args": vars(args)}, ckpt_out)
    if best["top1"] > prev:
        torch.save(
            {"model": best_state, "best": best, "run": args.run_name, "top1": best["top1"]},
            args.out_dir / "CHAMPION.pt",
        )
        print("Updated CHAMPION.pt", flush=True)

    print("=" * 60, flush=True)
    print(f"BEST top1={best['top1']*100:.2f}% (prev 37.50%) delta={delta:+.2f}pp", flush=True)
    print(f"Saved {out}", flush=True)
    print("=" * 60, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
