"""
Prepare the Corn Leaf Diseases dataset (Kaggle: yusufmurtaza01/corn-leaf-diseases)
into the .pt format used by this project:
    {"imgs": [N,H,W] uint8, "labels": {"disease": [N] int64}}

The dataset is YOLO-format (bounding box annotations). This script converts it
to image-level classification by assigning each image the most frequent class
across its annotations. Images are read directly from the zip.

Usage:
    python prepare_corn.py [--size 64] [--zip datasets/corn-leaf-diseases.zip]

Splits: 70% train / 15% val / 15% test (stratified per class, fixed seed).
Classes follow the order in data.yaml; index == label.
A class_names.json is saved alongside the splits.
"""

import argparse
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

TRAIN_FRAC  = 0.70
VAL_FRAC    = 0.15
IMG_EXTS    = {".jpg", ".jpeg", ".png", ".bmp"}
CLASS_NAMES = [
    "Corn__CommonRust",
    "Corn__GrayLeafSpot",
    "Corn__Healthy",
    "Corn__NorthernLeafBlight",
]


def dominant_class(label_bytes: bytes) -> int | None:
    """Return the most frequent class id in a YOLO label file."""
    counts: Counter = Counter()
    for line in label_bytes.decode().strip().splitlines():
        parts = line.split()
        if parts:
            counts[int(parts[0])] += 1
    return counts.most_common(1)[0][0] if counts else None


def build_index(zf: zipfile.ZipFile) -> list[tuple[str, int]]:
    """Return [(image_member, class_id), ...] for all labelled images."""
    members = zf.namelist()
    lbl_members = {
        m for m in members
        if ("labels/train/" in m or "labels/val/" in m) and m.endswith(".txt")
    }

    pairs = []
    for lbl_path in sorted(lbl_members):
        cls_id = dominant_class(zf.read(lbl_path))
        if cls_id is None:
            continue
        # derive image path: labels/ -> images/, strip .txt, try common exts
        img_base = lbl_path.replace("/labels/", "/images/").rsplit(".", 1)[0]
        img_path = None
        for ext in IMG_EXTS:
            candidate = img_base + ext
            if candidate in set(members):
                img_path = candidate
                break
        if img_path is None:
            continue
        pairs.append((img_path, cls_id))
    return pairs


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
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--zip",  type=Path, default=Path("datasets/corn-leaf-diseases.zip"))
    args = parser.parse_args()

    zip_path: Path = args.zip.resolve()
    if not zip_path.exists():
        print(f"ERROR: {zip_path} not found.")
        sys.exit(1)

    size = (args.size, args.size)
    rng  = np.random.default_rng(42)

    with zipfile.ZipFile(zip_path) as zf:
        pairs = build_index(zf)
        print(f"Found {len(pairs)} labelled images across all splits.\n")

        # group by class
        by_class: dict[int, list[str]] = {i: [] for i in range(len(CLASS_NAMES))}
        for img_path, cls_id in pairs:
            by_class[cls_id].append(img_path)

        train_imgs, train_labels = [], []
        val_imgs,   val_labels   = [], []
        test_imgs,  test_labels  = [], []

        for cls_id, img_paths in by_class.items():
            imgs = []
            for p in sorted(img_paths):
                arr = load_image(zf, p, size)
                if arr is not None:
                    imgs.append(arr)

            if not imgs:
                print(f"  WARNING: no valid images for class '{CLASS_NAMES[cls_id]}'")
                continue

            tr_idx, va_idx, te_idx = stratified_split(len(imgs), rng)

            train_imgs.extend(imgs[i] for i in tr_idx)
            train_labels.extend([cls_id] * len(tr_idx))
            val_imgs.extend(imgs[i] for i in va_idx)
            val_labels.extend([cls_id] * len(va_idx))
            test_imgs.extend(imgs[i] for i in te_idx)
            test_labels.extend([cls_id] * len(te_idx))

            print(f"  {CLASS_NAMES[cls_id]:35s}  total={len(imgs):4d}  "
                  f"train={len(tr_idx):3d}  val={len(va_idx):3d}  test={len(te_idx):3d}")

    out_dir = Path("datasets/corn") / f"{args.size}x{args.size}"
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

    class_map = {i: name for i, name in enumerate(CLASS_NAMES)}
    with open(out_dir / "class_names.json", "w") as f:
        json.dump(class_map, f, indent=2)

    print(f"\nAll files written to {out_dir}")


if __name__ == "__main__":
    main()
