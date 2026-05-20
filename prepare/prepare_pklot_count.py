"""
Prepare a car-count regression dataset from PKLot (Kaggle: ammarnassanalhajali/pklot-dataset).

Each sample is the full parking-lot image (grayscale, resized to --size x --size).
The label is the number of occupied spaces (category_id == 2) visible in that image.

Output format (mirrors the rest of the project):
    {"imgs": [N,H,W] uint8, "labels": {"car_count": [N] int64}}

Splits from the zip (train / valid / test) are written as train.pt / val.pt / test.pt
under datasets/pklot_count/{size}x{size}/.

Usage:
    python prepare_pklot_count.py [--size 128] [--zip datasets/pklot-dataset.zip]
"""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

SPLITS = {
    "train": "train",
    "val":   "valid",
    "test":  "test",
}


def process_split(zf, split_folder, size):
    with zf.open(f"{split_folder}/_annotations.coco.json") as f:
        ann = json.load(f)

    # Count occupied spots per image
    img_to_count = {img["id"]: 0 for img in ann["images"]}
    for a in ann["annotations"]:
        if a["category_id"] == 2:  # space-occupied
            img_to_count[a["image_id"]] = img_to_count.get(a["image_id"], 0) + 1

    img_info = {img["id"]: img["file_name"] for img in ann["images"]}

    imgs_out = []
    counts_out = []
    skipped = 0

    for img_id, count in img_to_count.items():
        fname = img_info[img_id]
        try:
            with zf.open(f"{split_folder}/{fname}") as f:
                img = Image.open(io.BytesIO(f.read())).convert("L")
        except (UnidentifiedImageError, KeyError, Exception):
            skipped += 1
            continue

        img = img.resize((size, size), Image.BILINEAR)
        imgs_out.append(np.array(img, dtype=np.uint8))
        counts_out.append(count)

    if skipped:
        print(f"  Warning: skipped {skipped} images")

    imgs_t   = torch.from_numpy(np.stack(imgs_out, axis=0))
    counts_t = torch.tensor(counts_out, dtype=torch.int64)
    return imgs_t, counts_t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=128,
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

    print(f"Processing PKLot count → grayscale {size}x{size}, car count per image")

    with zipfile.ZipFile(args.zip) as zf:
        for split_name, folder in SPLITS.items():
            print(f"\n{split_name} ({folder}/) ...")
            imgs_t, counts_t = process_split(zf, folder, size)
            print(f"  count min={counts_t.min().item()}, max={counts_t.max().item()}, "
                  f"mean={counts_t.float().mean().item():.1f}, total={len(imgs_t)}")
            payload = {"imgs": imgs_t, "labels": {"car_count": counts_t}}
            torch.save(payload, out_dir / f"{split_name}.pt")
            print(f"  Saved {split_name}.pt")

    print(f"\nAll files written to {out_dir}")


if __name__ == "__main__":
    main()
