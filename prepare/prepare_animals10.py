"""
Prepare the Animals-10 dataset (Kaggle: alessiocorrado99/animals10) into the
.pt format used by this project: {"imgs": [N,H,W] uint8, "labels": {"animal": [N] int64}}

Usage:
    python prepare_animals10.py [--size 64] [--raw_dir datasets/animals10_raw]

Splits: 70% train / 15% val / 15% test (stratified per class, fixed seed).
Classes are sorted alphabetically by English name; the index is the label.
A class_names.json is saved alongside the splits so the mapping is explicit.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

TRANSLATE = {
    "cane": "dog", "cavallo": "horse", "elefante": "elephant",
    "farfalla": "butterfly", "gallina": "chicken", "gatto": "cat",
    "mucca": "cow", "pecora": "sheep", "ragno": "spider",
    "scoiattolo": "squirrel",
}

TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
# test gets the remainder


def load_class_images(class_dir: Path, size: tuple[int, int]) -> list[np.ndarray]:
    imgs = []
    for p in sorted(class_dir.iterdir()):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        try:
            img = Image.open(p).convert("L").resize(size, Image.BILINEAR)
            imgs.append(np.array(img, dtype=np.uint8))
        except (UnidentifiedImageError, Exception):
            pass
    return imgs


def stratified_split(n: int, rng: np.random.Generator):
    idx = rng.permutation(n)
    n_train = int(n * TRAIN_FRAC)
    n_val   = int(n * VAL_FRAC)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def build_split_tensors(splits_per_class):
    """splits_per_class: list of (train_imgs, val_imgs, test_imgs, label_id)"""
    result = {}
    for split_name, split_idx in enumerate(["train", "val", "test"]):
        all_imgs   = []
        all_labels = []
        for train_imgs, val_imgs, test_imgs, label_id in splits_per_class:
            bucket = [train_imgs, val_imgs, test_imgs][split_idx if isinstance(split_idx, int) else ["train","val","test"].index(split_idx)]
            all_imgs.extend(bucket)
            all_labels.extend([label_id] * len(bucket))
        imgs_t   = torch.from_numpy(np.stack(all_imgs, axis=0))   # [N, H, W] uint8
        labels_t = torch.tensor(all_labels, dtype=torch.int64)
        result[["train", "val", "test"][split_idx]] = (imgs_t, labels_t)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=64, help="Output image size (square)")
    parser.add_argument("--raw_dir", type=Path,
                        default=Path("datasets/animals10_raw"),
                        help="Path to extracted animals10 zip")
    args = parser.parse_args()

    size = (args.size, args.size)
    raw_dir: Path = args.raw_dir.resolve()
    img_root = raw_dir / "raw-img"

    if not img_root.exists():
        print(f"ERROR: {img_root} not found. Did you extract animals10.zip?")
        sys.exit(1)

    class_dirs = sorted(
        [d for d in img_root.iterdir() if d.is_dir()],
        key=lambda d: TRANSLATE.get(d.name, d.name)   # sort by English name
    )

    english_names = [TRANSLATE.get(d.name, d.name) for d in class_dirs]
    print(f"Classes ({len(class_dirs)}): {english_names}")

    rng = np.random.default_rng(42)

    splits_per_class = []   # (train_imgs, val_imgs, test_imgs, label_id)
    for label_id, (class_dir, eng_name) in enumerate(zip(class_dirs, english_names)):
        imgs = load_class_images(class_dir, size)
        if not imgs:
            print(f"  WARNING: no images found in {class_dir}")
            continue
        tr_idx, va_idx, te_idx = stratified_split(len(imgs), rng)
        splits_per_class.append((
            [imgs[i] for i in tr_idx],
            [imgs[i] for i in va_idx],
            [imgs[i] for i in te_idx],
            label_id,
        ))
        print(f"  {eng_name:12s}  total={len(imgs):5d}  "
              f"train={len(tr_idx):4d}  val={len(va_idx):4d}  test={len(te_idx):4d}")

    # build tensors per split
    out_dir = Path("datasets/animals10") / f"{args.size}x{args.size}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_imgs, train_labels = [], []
    val_imgs,   val_labels   = [], []
    test_imgs,  test_labels  = [], []

    for tr_imgs, va_imgs, te_imgs, label_id in splits_per_class:
        train_imgs.extend(tr_imgs); train_labels.extend([label_id] * len(tr_imgs))
        val_imgs.extend(va_imgs);   val_labels.extend([label_id]   * len(va_imgs))
        test_imgs.extend(te_imgs);  test_labels.extend([label_id]  * len(te_imgs))

    for name, imgs, labels in [
        ("train", train_imgs, train_labels),
        ("val",   val_imgs,   val_labels),
        ("test",  test_imgs,  test_labels),
    ]:
        imgs_t   = torch.from_numpy(np.stack(imgs, axis=0))
        labels_t = torch.tensor(labels, dtype=torch.int64)
        payload  = {"imgs": imgs_t, "labels": {"animal": labels_t}}
        torch.save(payload, out_dir / f"{name}.pt")
        print(f"Saved {name}.pt  — {len(imgs_t)} samples")

    # save class index so the mapping is not implicit
    class_names = {i: name for i, name in enumerate(english_names)}
    with open(out_dir / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"\nAll files written to {out_dir}")


if __name__ == "__main__":
    main()
