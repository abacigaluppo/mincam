"""
Prepare the PKLot dataset (Kaggle: ammarnassanalhajali/pklot-dataset) into the
.pt format used by this project: {"imgs": [N,H,W] uint8, "labels": {"occupancy": [N] int64}}

For each image, the top-left parking space (bbox with smallest x+y) is cropped,
converted to grayscale, and resized to the target size. Label is binary:
    0 = space-empty
    1 = space-occupied

The zip already contains train/valid/test splits which are used directly.

Usage:
    python prepare_pklot.py [--size 64] [--zip datasets/pklot-dataset.zip]
"""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

CATEGORY_LABEL = {
    1: 0,  # space-empty  → 0
    2: 1,  # space-occupied → 1
}

SPLITS = {
    "train": "train",
    "val":   "valid",
    "test":  "test",
}


def process_split(zf, split_folder, size):
    with zf.open(f"{split_folder}/_annotations.coco.json") as f:
        ann = json.load(f)

    # Build image_id → annotations map (skip parent category 0)
    img_to_anns = {}
    for a in ann["annotations"]:
        if a["category_id"] not in CATEGORY_LABEL:
            continue
        img_to_anns.setdefault(a["image_id"], []).append(a)

    # Build image_id → file_name map
    img_info = {img["id"]: img["file_name"] for img in ann["images"]}

    imgs_out = []
    labels_out = []
    skipped = 0

    for img_id, anns in img_to_anns.items():
        # Pick the top-left space (smallest x + y)
        top_left = min(anns, key=lambda a: a["bbox"][0] + a["bbox"][1])
        label = CATEGORY_LABEL[top_left["category_id"]]
        x, y, w, h = top_left["bbox"]
        x, y, w, h = int(x), int(y), int(np.ceil(w)), int(np.ceil(h))

        fname = img_info[img_id]
        try:
            with zf.open(f"{split_folder}/{fname}") as f:
                img = Image.open(io.BytesIO(f.read())).convert("L")
        except (UnidentifiedImageError, KeyError, Exception):
            skipped += 1
            continue

        # Crop and resize
        crop = img.crop((x, y, x + w, y + h))
        crop = crop.resize((size, size), Image.BILINEAR)
        imgs_out.append(np.array(crop, dtype=np.uint8))
        labels_out.append(label)

    if skipped:
        print(f"  Warning: skipped {skipped} images")

    imgs_t   = torch.from_numpy(np.stack(imgs_out, axis=0))
    labels_t = torch.tensor(labels_out, dtype=torch.int64)
    return imgs_t, labels_t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=64,
                        help="Output image size (square)")
    parser.add_argument("--zip", type=Path,
                        default=Path("datasets/pklot-dataset.zip"),
                        help="Path to pklot-dataset.zip")
    args = parser.parse_args()

    if not args.zip.exists():
        print(f"ERROR: {args.zip} not found.")
        raise SystemExit(1)

    size = args.size
    out_dir = Path("..") / "datasets/pklot_count" / f"{size}x{size}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Processing PKLot → grayscale {size}x{size}, top-left space per image")

    with zipfile.ZipFile(args.zip) as zf:
        for split_name, folder in SPLITS.items():
            print(f"\n{split_name} ({folder}/) ...")
            imgs_t, labels_t = process_split(zf, folder, size)
            n_empty = (labels_t == 0).sum().item()
            n_occupied = (labels_t == 1).sum().item()
            print(f"  empty={n_empty}, occupied={n_occupied}, total={len(imgs_t)}")
            payload = {"imgs": imgs_t, "labels": {"occupancy": labels_t}}
            torch.save(payload, out_dir / f"{split_name}.pt")
            print(f"  Saved {split_name}.pt")

    print(f"\nAll files written to {out_dir}")


if __name__ == "__main__":
    main()
