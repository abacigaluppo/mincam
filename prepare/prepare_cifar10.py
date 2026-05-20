"""
Prepare CIFAR-10 from the Kaggle CSV zip (cifar10-python-in-csv.zip) into the
.pt format used by this project: {"imgs": [N,H,W] uint8, "labels": {"label": [N] int64}}

Pixels in the CSV are stored as 3072 values in R-G-B channel-first order
(1024 R, 1024 G, 1024 B) for 32x32 images. We convert to grayscale and
optionally resize.

Usage:
    python prepare_cifar10.py [--size 32] [--zip datasets/cifar10-python-in-csv.zip]

Splits: 85% train / 15% val from the CSV train split; CSV test split → test.
Fixed seed for reproducibility.
"""

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

CLASS_NAMES = {
    0: "airplane", 1: "automobile", 2: "bird", 3: "cat", 4: "deer",
    5: "dog", 6: "frog", 7: "horse", 8: "ship", 9: "truck",
}

VAL_FRAC  = 0.15
TEST_FRAC = 0.15


def read_train_csv(zf):
    """Read train.csv which has 3072 pixel columns + label column."""
    with zf.open("train.csv") as f:
        reader = csv.reader(io.TextIOWrapper(f))
        next(reader)  # skip header
        rows = [row for row in reader]

    pixels = np.array([[int(v) for v in row[:-1]] for row in rows], dtype=np.uint8)
    labels = np.array([int(row[-1]) for row in rows], dtype=np.int64)
    return pixels, labels


def pixels_to_grayscale(pixels, size):
    """pixels: [N, 3072] uint8 RGB channel-first → [N, size, size] uint8 grayscale"""
    n = pixels.shape[0]
    r = pixels[:, :1024].reshape(n, 32, 32)
    g = pixels[:, 1024:2048].reshape(n, 32, 32)
    b = pixels[:, 2048:].reshape(n, 32, 32)

    imgs = []
    for i in range(n):
        rgb = np.stack([r[i], g[i], b[i]], axis=2)  # HxWx3
        img = Image.fromarray(rgb, mode="RGB").convert("L")
        if size != 32:
            img = img.resize((size, size), Image.BILINEAR)
        imgs.append(np.array(img, dtype=np.uint8))

    return np.stack(imgs, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=32,
                        help="Output image size (square)")
    parser.add_argument("--zip", type=Path,
                        default=Path("datasets/cifar10-python-in-csv.zip"),
                        help="Path to cifar10-python-in-csv.zip")
    args = parser.parse_args()

    if not args.zip.exists():
        print(f"ERROR: {args.zip} not found.")
        raise SystemExit(1)

    print(f"Reading {args.zip} ...")
    with zipfile.ZipFile(args.zip) as zf:
        all_pixels, all_labels = read_train_csv(zf)

    print(f"  Total rows: {len(all_labels)}")

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(all_labels))
    n_val  = int(len(all_labels) * VAL_FRAC)
    n_test = int(len(all_labels) * TEST_FRAC)
    val_idx   = idx[:n_val]
    test_idx  = idx[n_val:n_val + n_test]
    train_idx = idx[n_val + n_test:]

    size = args.size
    print(f"Converting to grayscale {size}x{size} ...")

    splits = {
        "train": (all_pixels[train_idx], all_labels[train_idx]),
        "val":   (all_pixels[val_idx],   all_labels[val_idx]),
        "test":  (all_pixels[test_idx],  all_labels[test_idx]),
    }

    out_dir = Path("datasets/cifar10") / f"{size}x{size}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, (pixels, labels) in splits.items():
        imgs = pixels_to_grayscale(pixels, size)
        imgs_t   = torch.from_numpy(imgs)
        labels_t = torch.tensor(labels, dtype=torch.int64)
        payload  = {"imgs": imgs_t, "labels": {"label": labels_t}}
        torch.save(payload, out_dir / f"{name}.pt")
        print(f"Saved {name}.pt — {len(imgs_t)} samples")

    with open(out_dir / "class_names.json", "w") as f:
        json.dump(CLASS_NAMES, f, indent=2)

    print(f"\nAll files written to {out_dir}")


if __name__ == "__main__":
    main()
