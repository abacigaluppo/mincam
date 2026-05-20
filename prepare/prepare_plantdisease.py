"""
Prepare the PlantVillage plant-disease dataset into the .pt format used by
this project: {"imgs": [N,H,W] uint8, "labels": {"disease": [N] int64}}

The zip can be obtained from Kaggle (vipoooool/new-plant-diseases-dataset or
abdallahalidev/plantvillage-dataset).  This script reads images directly from
the zip without fully extracting it.

Usage:
    python prepare_plantdisease.py [--size 64] [--zip datasets/plantdisease.zip]

Splits: 70% train / 15% val / 15% test (stratified per class, fixed seed).
Classes are sorted alphabetically; index == label.
A class_names.json is saved alongside the splits so the mapping is explicit.
"""

import argparse
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
IMG_EXTS   = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_zip(zf: zipfile.ZipFile) -> dict[str, list[str]]:
    """Return {class_name: [member_path, ...]} skipping directories."""
    cls_to_paths: dict[str, list[str]] = defaultdict(list)
    for member in zf.namelist():
        if member.endswith("/"):
            continue
        parts = member.split("/")
        if len(parts) < 2:
            continue
        cls_name = parts[-2]
        if Path(parts[-1]).suffix.lower() in IMG_EXTS:
            cls_to_paths[cls_name].append(member)
    return cls_to_paths


def load_image(zf: zipfile.ZipFile, member: str, size: tuple[int, int]) -> np.ndarray | None:
    try:
        data = zf.read(member)
        img  = Image.open(io.BytesIO(data)).convert("L").resize(size, Image.BILINEAR)
        return np.array(img, dtype=np.uint8)
    except (UnidentifiedImageError, Exception):
        return None


def stratified_split(n: int, rng: np.random.Generator):
    idx     = rng.permutation(n)
    n_train = int(n * TRAIN_FRAC)
    n_val   = int(n * VAL_FRAC)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=64, help="Output image size (square)")
    parser.add_argument("--zip",  type=Path,
                        default=Path("datasets/plantdisease.zip"),
                        help="Path to plantdisease.zip")
    args = parser.parse_args()

    zip_path: Path = args.zip.resolve()
    if not zip_path.exists():
        print(f"ERROR: {zip_path} not found.")
        sys.exit(1)

    size = (args.size, args.size)
    rng  = np.random.default_rng(42)

    with zipfile.ZipFile(zip_path) as zf:
        cls_to_paths = parse_zip(zf)
        class_names  = sorted(cls_to_paths.keys())
        print(f"Classes ({len(class_names)}): {class_names}\n")

        train_imgs, train_labels = [], []
        val_imgs,   val_labels   = [], []
        test_imgs,  test_labels  = [], []

        for label_id, cls_name in enumerate(class_names):
            paths = sorted(cls_to_paths[cls_name])
            imgs  = []
            for p in paths:
                arr = load_image(zf, p, size)
                if arr is not None:
                    imgs.append(arr)

            if not imgs:
                print(f"  WARNING: no valid images for class '{cls_name}'")
                continue

            tr_idx, va_idx, te_idx = stratified_split(len(imgs), rng)

            train_imgs.extend(imgs[i] for i in tr_idx)
            train_labels.extend([label_id] * len(tr_idx))
            val_imgs.extend(imgs[i] for i in va_idx)
            val_labels.extend([label_id] * len(va_idx))
            test_imgs.extend(imgs[i] for i in te_idx)
            test_labels.extend([label_id] * len(te_idx))

            print(f"  {cls_name:50s}  total={len(imgs):5d}  "
                  f"train={len(tr_idx):4d}  val={len(va_idx):4d}  test={len(te_idx):4d}")

    out_dir = Path("datasets/plantdisease") / f"{args.size}x{args.size}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, imgs, labels in [
        ("train", train_imgs, train_labels),
        ("val",   val_imgs,   val_labels),
        ("test",  test_imgs,  test_labels),
    ]:
        imgs_t   = torch.from_numpy(np.stack(imgs, axis=0))
        labels_t = torch.tensor(labels, dtype=torch.int64)
        payload  = {"imgs": imgs_t, "labels": {"disease": labels_t}}
        torch.save(payload, out_dir / f"{split_name}.pt")
        print(f"Saved {split_name}.pt  — {len(imgs_t)} samples")

    class_map = {i: name for i, name in enumerate(class_names)}
    with open(out_dir / "class_names.json", "w") as f:
        json.dump(class_map, f, indent=2)

    print(f"\nAll files written to {out_dir}")


if __name__ == "__main__":
    main()
