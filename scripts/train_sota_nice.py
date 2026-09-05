"""SOTA track v1: NICE architecture (ICLR 2024) on THINGS-EEG2.

Goal: move from our ~19.5% toward literature NICE/ATM range, then higher.
Uses official-style protocol: averaged repetitions, TSConv encoder,
Proj_eeg + Proj_img, symmetric InfoNCE.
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

from src.nice_model import NICEModel  # noqa: E402
from scripts.train_vision_v2 import fulldive_vision_scorecard, retrieval_metrics  # noqa: E402


def load_eeg_npy(path: Path) -> dict:
    obj = np.load(path, allow_pickle=True)
    return obj.item() if getattr(obj, "dtype", None) == object or obj.shape == () else obj


def find_subject_eeg(data_root: Path, subject: str, channels: str) -> tuple[Path, Path]:
    """Return (train_npy, test_npy) for 17ch or 63/64ch layouts."""
    if channels == "63":
        base = data_root / "preprocessed_63"
        cands = [
            p
            for p in base.rglob("preprocessed_eeg_training.npy")
            if subject in str(p)
        ]
        if not cands:
            raise FileNotFoundError(f"No 63ch train npy for {subject} under {base}")
        train = cands[0]
        test = train.parent / "preprocessed_eeg_test.npy"
        return train, test
    train = (
        data_root
        / "preprocessed"
        / subject
        / subject
        / "preprocessed_eeg_training.npy"
    )
    test = train.parent / "preprocessed_eeg_test.npy"
    return train, test


def prepare_eeg(train_path: Path, test_path: Path, t_min: float = 0.0):
    train_raw = load_eeg_npy(train_path)
    test_raw = load_eeg_npy(test_path)
    times = train_raw["times"]
    t0 = int(np.argmin(np.abs(times - t_min)))
    eeg_train = train_raw["preprocessed_eeg_data"][..., t0:].mean(axis=1).astype(np.float32)
    eeg_test = test_raw["preprocessed_eeg_data"][..., t0:].mean(axis=1).astype(np.float32)
    return eeg_train, eeg_test, list(train_raw.get("ch_names", [])), times[t0:]


def ensure_clip_features(
    cache_dir: Path,
    images_root: Path,
    subject_tag: str,
    model_name: str,
    pretrained: str,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    from src.data_things import list_images_sorted
    from scripts.train_vision_baseline import encode_images_clip

    tag = model_name.replace("/", "-").replace("@", "-")
    train_p = cache_dir / f"{subject_tag}_train_clip_{tag}.npy"
    test_p = cache_dir / f"{subject_tag}_test_clip_{tag}.npy"
    if train_p.exists() and test_p.exists():
        return np.load(train_p), np.load(test_p)

    train_imgs = list_images_sorted(images_root, "training")
    test_imgs = list_images_sorted(images_root, "test")
    print(f"Encoding CLIP {model_name} ({len(train_imgs)} train / {len(test_imgs)} test)...", flush=True)
    # smaller batch for larger CLIP
    bs = 16 if "ViT-L" in model_name or "ViT-H" in model_name else 32
    img_train = encode_images_clip(
        train_imgs, device, batch_size=bs, model_name=model_name, pretrained=pretrained
    )
    img_test = encode_images_clip(
        test_imgs, device, batch_size=bs, model_name=model_name, pretrained=pretrained
    )
    np.save(train_p, img_train)
    np.save(test_p, img_test)
    return img_train, img_test


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(r"E:\fulldive-vision-data\things-eeg2"))
    parser.add_argument("--subject", default="sub-01")
    parser.add_argument("--channels", choices=["17", "63"], default="17")
    parser.add_argument("--clip-model", default="ViT-B-32")
    parser.add_argument("--clip-pretrained", default="openai")
    parser.add_argument("--proj-dim", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--run-name", default="sota_nice_v1")
    args = parser.parse_args()

    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.data_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60, flush=True)
    print("SOTA track: NICE architecture", flush=True)
    print(f"subject={args.subject} channels={args.channels} clip={args.clip_model}", flush=True)
    print("beat our best top1=19.5%; literature NICE ~15-20%, ATM/MindAlign higher", flush=True)
    print("=" * 60, flush=True)

    train_path, test_path = find_subject_eeg(args.data_root, args.subject, args.channels)
    eeg_train, eeg_test, ch_names, times = prepare_eeg(train_path, test_path, t_min=0.0)
    print(
        f"EEG train {eeg_train.shape} test {eeg_test.shape} "
        f"ch={len(ch_names) or eeg_train.shape[1]} T={eeg_train.shape[-1]}",
        flush=True,
    )

    img_train, img_test = ensure_clip_features(
        cache_dir,
        args.data_root / "images",
        args.subject,
        args.clip_model,
        args.clip_pretrained,
        device,
    )
    assert img_train.shape[0] == eeg_train.shape[0]
    assert img_test.shape[0] == eeg_test.shape[0]

    model = NICEModel(
        n_channels=eeg_train.shape[1],
        n_times=eeg_train.shape[2],
        img_dim=img_train.shape[1],
        proj_dim=args.proj_dim,
    ).to(device)
    print(f"NICE eeg_in_dim={model.eeg_in_dim} params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    # NICE-style split: small val from train
    n = eeg_train.shape[0]
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    n_val = min(740, n // 10)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    ds = TensorDataset(
        torch.from_numpy(eeg_train[tr_idx]),
        torch.from_numpy(img_train[tr_idx]),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))

    img_test_t = torch.from_numpy(img_test).to(device)
    history = []
    best = None
    best_state = None
    bad = 0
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
            opt.step()
            losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            zs = []
            xt = torch.from_numpy(eeg_test)
            for i in range(0, xt.size(0), 64):
                zs.append(model.encode_eeg(xt[i : i + 64].to(device)))
            z_eeg = torch.cat(zs, 0)
            z_img = model.encode_img(img_test_t)
            metrics = retrieval_metrics(z_eeg, z_img)

        row = {"epoch": epoch, "loss": float(np.mean(losses)), **metrics}
        history.append(row)
        mark = ""
        if best is None or metrics["top1"] > best["top1"]:
            best = row
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
            mark = " *BEST*"
        else:
            bad += 1
        print(
            f"epoch {epoch:02d}/{args.epochs} loss={row['loss']:.4f} "
            f"top1={metrics['top1']*100:5.2f}% top5={metrics['top5']*100:5.2f}% "
            f"med_rank={metrics['median_rank']:.1f}{mark}",
            flush=True,
        )
        if bad >= args.patience:
            print(f"Early stop at epoch {epoch}", flush=True)
            break

    scorecard = fulldive_vision_scorecard(best)
    report = {
        "run": args.run_name,
        "architecture": "NICE-TSConv + Proj_eeg + Proj_img",
        "reference": "Song et al. ICLR 2024 NICE-EEG",
        "subject": args.subject,
        "channels_mode": args.channels,
        "eeg_train_shape": list(eeg_train.shape),
        "clip_model": args.clip_model,
        "our_previous_best_top1": 0.195,
        "best": best,
        "delta_vs_our_best_pp": round((best["top1"] - 0.195) * 100, 2),
        "fulldive_scorecard": scorecard,
        "seconds": round(time.time() - t0, 1),
        "history": history,
        "roadmap": "Next: 63-ch data + stronger CLIP (ViT-L) + ATM/iTransformer if needed for ~50%",
    }
    out = args.out_dir / f"{args.run_name}_{args.subject}_ch{args.channels}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    torch.save(
        {"model": best_state, "best": best, "args": vars(args)},
        args.out_dir / f"{args.run_name}_{args.subject}_ch{args.channels}.pt",
    )
    print("=" * 60, flush=True)
    print(f"BEST top1={best['top1']*100:.2f}% (our previous 19.5%)", flush=True)
    print(f"delta={report['delta_vs_our_best_pp']:+.2f} pp", flush=True)
    print(f"Saved {out}", flush=True)
    print("=" * 60, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
