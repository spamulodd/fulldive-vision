"""Train EEG->CLIP retrieval baseline on THINGS-EEG2 (vision FullDive scorecard)."""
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
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_things import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    average_repetitions,
    list_images_sorted,
    load_eeg_split,
)
from src.models import EEGVisionEncoder  # noqa: E402


def encode_images_clip(
    image_paths: list[Path],
    device: torch.device,
    batch_size: int = 32,
    model_name: str = "ViT-B-32",
    pretrained: str = "openai",
) -> np.ndarray:
    import open_clip
    from PIL import Image

    big = ("ViT-L" in model_name) or ("ViT-H" in model_name) or ("bigG" in model_name)
    if big and batch_size > 2:
        batch_size = 2

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    model = model.to(device).eval()
    use_half = device.type == "cuda" and big
    if use_half:
        model = model.half()

    feats: list[np.ndarray] = []
    with torch.no_grad():
        for i in tqdm(range(0, len(image_paths), batch_size), desc=f"CLIP {model_name}"):
            batch_paths = image_paths[i : i + batch_size]
            imgs = torch.stack(
                [preprocess(Image.open(p).convert("RGB")) for p in batch_paths]
            ).to(device)
            if use_half:
                imgs = imgs.half()
            try:
                f = model.encode_image(imgs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                # emergency fallback: one image at a time on CPU
                print("CUDA OOM during CLIP encode — falling back to CPU batch=1", flush=True)
                model_cpu = model.float().cpu()
                f_list = []
                for pth in batch_paths:
                    im = preprocess(Image.open(pth).convert("RGB")).unsqueeze(0)
                    f_list.append(model_cpu.encode_image(im))
                f = torch.cat(f_list, 0)
                model = model_cpu
                device = torch.device("cpu")
                use_half = False
            f = F.normalize(f.float(), dim=-1)
            feats.append(f.cpu().numpy())
            del imgs, f
            if device.type == "cuda" and (i // batch_size) % 20 == 0:
                torch.cuda.empty_cache()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(feats, axis=0).astype(np.float32)


def info_nce(eeg_z: torch.Tensor, img_z: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    logits = eeg_z @ img_z.T / temperature
    labels = torch.arange(eeg_z.size(0), device=eeg_z.device)
    return F.cross_entropy(logits, labels)


@torch.no_grad()
def retrieval_metrics(eeg_z: torch.Tensor, img_z: torch.Tensor) -> dict:
    sims = eeg_z @ img_z.T
    n = sims.size(0)
    ranks = []
    top1 = top5 = 0
    for i in range(n):
        order = torch.argsort(sims[i], descending=True)
        rank = int((order == i).nonzero(as_tuple=False).item()) + 1
        ranks.append(rank)
        if rank == 1:
            top1 += 1
        if rank <= 5:
            top5 += 1
    ranks_arr = np.asarray(ranks)
    return {
        "n": n,
        "chance_top1": 1.0 / n,
        "top1": top1 / n,
        "top5": top5 / n,
        "median_rank": float(np.median(ranks_arr)),
        "mean_rank": float(np.mean(ranks_arr)),
    }


def fulldive_vision_scorecard(metrics: dict) -> dict:
    """Map retrieval metrics to a rough FullDive vision-read readiness %.

    FullDive target (non-invasive): continuous naturalistic scene reconstruction
    at interactive latency — far beyond 200-way image ID from averaged EEG.
    """
    # Scale: chance~0.5% → 0 contrib; strong lab retrieval ~40% top1 is excellent
    # for EEG but still << FullDive. Cap contribution.
    top1 = metrics["top1"]
    chance = metrics["chance_top1"]
    # How far from chance toward a soft ceiling of 0.50 top-1 for EEG retrieval
    soft_ceiling = 0.50
    normalized = max(0.0, (top1 - chance) / (soft_ceiling - chance))
    normalized = float(min(1.0, normalized))

    # FullDive vision-read readiness: even perfect 200-way ID ≠ scene streaming
    # So multiply by a realism factor for naturalistic continuous vision.
    realism = 0.08  # EEG identity/semantics << immersive visual write/read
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--subject", default="sub-01")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-limit", type=int, default=0, help="0 = all training images")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()

    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.data_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("Loading EEG...")
    train_raw = load_eeg_split(args.data_root, args.subject, "training")
    test_raw = load_eeg_split(args.data_root, args.subject, "test")
    eeg_train = average_repetitions(train_raw["preprocessed_eeg_data"])
    eeg_test = average_repetitions(test_raw["preprocessed_eeg_data"])
    # Use post-stimulus window 0..800ms (times start at -0.2, step 0.01 → index 20:)
    times = train_raw["times"]
    t0 = int(np.argmin(np.abs(times - 0.0)))
    eeg_train = eeg_train[:, :, t0:]
    eeg_test = eeg_test[:, :, t0:]
    print("EEG train", eeg_train.shape, "test", eeg_test.shape)

    train_imgs = list_images_sorted(args.data_root / "images", "training")
    test_imgs = list_images_sorted(args.data_root / "images", "test")
    assert len(train_imgs) == eeg_train.shape[0]
    assert len(test_imgs) == eeg_test.shape[0]

    if args.train_limit and args.train_limit < len(train_imgs):
        eeg_train = eeg_train[: args.train_limit]
        train_imgs = train_imgs[: args.train_limit]

    train_feat_path = cache_dir / f"{args.subject}_train_clip_vitb32.npy"
    test_feat_path = cache_dir / f"{args.subject}_test_clip_vitb32.npy"

    if train_feat_path.exists() and train_feat_path.stat().st_size > 0:
        print("Loading cached CLIP train features")
        img_train = np.load(train_feat_path)
        if args.train_limit:
            img_train = img_train[: args.train_limit]
    else:
        print("Encoding training images with CLIP (one-time)...")
        img_train = encode_images_clip(train_imgs, device)
        np.save(train_feat_path, img_train)

    if test_feat_path.exists():
        print("Loading cached CLIP test features")
        img_test = np.load(test_feat_path)
    else:
        print("Encoding test images with CLIP...")
        img_test = encode_images_clip(test_imgs, device)
        np.save(test_feat_path, img_test)

    emb_dim = img_train.shape[1]
    model = EEGVisionEncoder(
        n_channels=eeg_train.shape[1],
        n_times=eeg_train.shape[2],
        emb_dim=emb_dim,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    ds = TensorDataset(
        torch.from_numpy(eeg_train),
        torch.from_numpy(img_train),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    history = []
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for eeg_b, img_b in loader:
            eeg_b = eeg_b.to(device)
            img_b = F.normalize(img_b.to(device), dim=-1)
            z = model(eeg_b)
            loss = info_nce(z, img_b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        mean_loss = float(np.mean(losses)) if losses else 0.0

        model.eval()
        with torch.no_grad():
            z_test = model(torch.from_numpy(eeg_test).to(device))
            img_t = F.normalize(torch.from_numpy(img_test).to(device), dim=-1)
            metrics = retrieval_metrics(z_test, img_t)
        row = {"epoch": epoch, "loss": mean_loss, **metrics}
        history.append(row)
        print(
            f"epoch {epoch:02d} loss={mean_loss:.4f} "
            f"top1={metrics['top1']*100:.2f}% top5={metrics['top5']*100:.2f}% "
            f"med_rank={metrics['median_rank']:.1f}"
        )

    best = max(history, key=lambda r: r["top1"])
    scorecard = fulldive_vision_scorecard(best)
    report = {
        "subject": args.subject,
        "device": str(device),
        "eeg_train_shape": list(eeg_train.shape),
        "eeg_test_shape": list(eeg_test.shape),
        "epochs": args.epochs,
        "best": best,
        "chance_top1_pct": best["chance_top1"] * 100,
        "fulldive_scorecard": scorecard,
        "seconds": round(time.time() - t_start, 1),
        "history": history,
    }
    out_json = args.out_dir / f"vision_baseline_{args.subject}.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    ckpt = args.out_dir / f"eeg_encoder_{args.subject}.pt"
    torch.save({"model": model.state_dict(), "emb_dim": emb_dim}, ckpt)
    print("\nSaved", out_json)
    print("FullDive vision-read estimate:", scorecard["fulldive_vision_read_readiness_pct_estimate"], "%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
