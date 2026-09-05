"""Download THINGS-EEG2 preprocessed EEG + images from OSF (vision decoding)."""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

OSF_API = "https://api.osf.io/v2"
# Preprocessed EEG project node: https://osf.io/anp5v/
PREPROC_NODE = "anp5v"
# Image set node: https://osf.io/y63gw/
IMAGES_NODE = "y63gw"


def list_files(node_id: str) -> list[dict]:
    url = f"{OSF_API}/nodes/{node_id}/files/osfstorage/"
    files: list[dict] = []
    while url:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        payload = r.json()
        for item in payload["data"]:
            attrs = item["attributes"]
            files.append(
                {
                    "name": attrs["name"],
                    "kind": attrs["kind"],
                    "size": attrs.get("size") or 0,
                    "download": item["links"].get("download"),
                    "id": item["id"],
                }
            )
        url = payload.get("links", {}).get("next")
    return files


def download_file(url: str, dest: Path, label: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {label} already exists ({dest})")
        return
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=label
        ) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
        tmp.replace(dest)
    print(f"[ok] {dest}")


def unzip(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    print(f"[unzip] {zip_path.name} -> {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(r"E:\fulldive-vision-data"),
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=["sub-01"],
        help="Subject zip names without extension, e.g. sub-01",
    )
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--with-images", action="store_true", default=True)
    parser.add_argument("--no-images", action="store_true")
    args = parser.parse_args()
    with_images = args.with_images and not args.no_images

    print("Listing preprocessed EEG files...")
    preproc = list_files(PREPROC_NODE)
    print(json.dumps([{k: f[k] for k in ("name", "kind", "size")} for f in preproc], indent=2))

    print("\nListing image files...")
    images = list_files(IMAGES_NODE)
    print(json.dumps([{k: f[k] for k in ("name", "kind", "size")} for f in images], indent=2))

    if args.list_only:
        return 0

    eeg_dir = args.data_root / "things-eeg2" / "preprocessed"
    img_dir = args.data_root / "things-eeg2" / "images"
    eeg_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    wanted = {f"{s}.zip" for s in args.subjects}
    for f in preproc:
        if f["kind"] == "file" and f["name"] in wanted and f["download"]:
            dest = eeg_dir / f["name"]
            download_file(f["download"], dest, f["name"])
            unzip(dest, eeg_dir / f["name"].replace(".zip", ""))

    if with_images:
        # Prefer test images first (smaller), then training if present
        priority = ["test_images.zip", "training_images.zip"]
        by_name = {f["name"]: f for f in images if f["kind"] == "file"}
        for name in priority:
            f = by_name.get(name)
            if not f or not f["download"]:
                continue
            dest = img_dir / name
            download_file(f["download"], dest, name)
            unzip(dest, img_dir / name.replace(".zip", ""))

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
