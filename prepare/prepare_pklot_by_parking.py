"""
Cluster PKLot images by parking lot using k-means on image thumbnails,
then produce one dataset per cluster ready for MInCam training.

Pipeline
--------
1. Load every image from all splits (train / valid / test) in the Roboflow zip.
2. Resize each full image to THUMB_SIZE x THUMB_SIZE → Sobel gradient vector.
3. PCA(n_components) + k-means(k=3) to find 3 parking lots.
4. Save a validation grid PNG so you can confirm each cluster = one parking lot.
5. For each cluster save:
   - raw/{train,valid,test}/  with the original 640x640 JPEG images
   - raw/{train,valid,test}/_annotations.coco.json  (filtered COCO subset)
   - {size}x{size}/{train,val,test}.pt  (full image + occupied-space count)

Output .pt format:
    {"imgs": [N,H,W] uint8,  "labels": {"car_count": [N] int64}}
    imgs      = full parking-lot image resized to size×size
    car_count = number of occupied spaces (category_id==2) in that image

Output layout (under datasets/):
    pklot_parking{0,1,2}/
        raw/
            train/   _annotations.coco.json  *.jpg
            valid/   _annotations.coco.json  *.jpg
            test/    _annotations.coco.json  *.jpg
        64x64/
            train.pt  val.pt  test.pt

Usage
-----
    python prepare_pklot_by_parking.py [--size 64] [--zip datasets/pklot-dataset.zip]
"""

import argparse
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

SPLITS      = {"train": "train", "val": "valid", "test": "test"}
N_CLUSTERS  = 3
THUMB_SIZE  = 64    # pixels – used only for clustering features
GRID_SIZE   = 200   # pixels – thumbnail size in the validation grid PNG
PCA_DIMS    = 50
RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_split(zf: zipfile.ZipFile, split_folder: str, img_size: int = 0):
    """
    Return:
        records   – list of dicts, one per valid image
        coco_data – the raw parsed COCO dict for this split

    Each record:
        fname      – filename inside the zip
        split      – zip folder name  ("train" / "valid" / "test")
        image_id   – COCO image id (int)
        raw_bytes  – original JPEG bytes (decoded per resolution in save_pt_datasets)
        thumb_vec  – float32 Sobel-gradient flat array for clustering
        grid_thumb – uint8 (GRID_SIZE, GRID_SIZE) for validation grid
        car_count  – int, number of occupied spaces (category_id==2)
    """
    with zf.open(f"{split_folder}/_annotations.coco.json") as f:
        coco_data = json.load(f)

    # Count occupied spaces per image (default 0 for unannotated images)
    img_to_count: dict = {img["id"]: 0 for img in coco_data["images"]}
    for a in coco_data["annotations"]:
        if a["category_id"] == 2:   # space-occupied
            img_to_count[a["image_id"]] += 1

    img_info = {img["id"]: img["file_name"] for img in coco_data["images"]}

    records = []
    skipped = 0
    for img_id, count in img_to_count.items():
        fname = img_info[img_id]
        try:
            with zf.open(f"{split_folder}/{fname}") as f:
                raw_bytes = f.read()
            pil_img = Image.open(io.BytesIO(raw_bytes)).convert("L")
        except (UnidentifiedImageError, KeyError, Exception):
            skipped += 1
            continue

        # Clustering feature: Sobel gradient magnitude, brightness-invariant.
        # Gradients capture the geometric structure (parking lines, building
        # edges, camera angle) which is constant across all images from the
        # same parking lot, regardless of lighting, weather, or car presence.
        thumb_arr = np.array(
            pil_img.resize((THUMB_SIZE, THUMB_SIZE), Image.Resampling.BILINEAR),
            dtype=np.float32
        )
        gx = np.gradient(thumb_arr, axis=1)
        gy = np.gradient(thumb_arr, axis=0)
        grad = np.sqrt(gx ** 2 + gy ** 2)
        grad = (grad - grad.mean()) / (grad.std() + 1e-8)
        thumb_vec = grad.flatten()

        # Validation grid thumbnail
        grid_thumb = np.array(
            pil_img.resize((GRID_SIZE, GRID_SIZE), Image.Resampling.BILINEAR),
            dtype=np.uint8
        )

        records.append({
            "fname":      fname,
            "split":      split_folder,
            "image_id":   img_id,
            "raw_bytes":  raw_bytes,   # original JPEG – decoded per size in save_pt_datasets
            "thumb_vec":  thumb_vec,
            "grid_thumb": grid_thumb,
            "car_count":  count,
        })

    if skipped:
        print(f"  Warning: skipped {skipped} images in {split_folder}/")
    return records, coco_data


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def cluster_records(records: list):
    X = np.stack([r["thumb_vec"] for r in records], axis=0)

    print(f"  PCA {X.shape[1]}d → {PCA_DIMS}d …")
    pca = PCA(n_components=PCA_DIMS, random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X)
    print(f"  Explained variance: {pca.explained_variance_ratio_.sum():.1%}")

    print(f"  K-means (k={N_CLUSTERS}) …")
    km = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=RANDOM_SEED)
    return km.fit_predict(X_pca)


# ---------------------------------------------------------------------------
# Validation grid
# ---------------------------------------------------------------------------

def save_validation_grid(records_by_cluster: dict, out_path: Path,
                         n_samples: int = 8):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available – skipping validation grid")
        return

    fig, axes = plt.subplots(N_CLUSTERS, n_samples,
                             figsize=(n_samples * 2.2, N_CLUSTERS * 2.4 + 0.6))

    for c in range(N_CLUSTERS):
        recs = records_by_cluster[c]
        step = max(1, len(recs) // n_samples)
        sampled = recs[::step][:n_samples]
        for j in range(n_samples):
            ax = axes[c][j]
            if j < len(sampled):
                ax.imshow(sampled[j]["grid_thumb"], cmap="gray",
                          vmin=0, vmax=255, interpolation="nearest")
                ax.set_title(sampled[j]["fname"][:10], fontsize=5)
            ax.axis("off")
        axes[c][0].set_ylabel(
            f"Cluster {c}\n(n={len(recs)})", fontsize=9,
            rotation=90, va="center")

    plt.suptitle(
        "PKLot parking-lot clusters — verify each row = one parking lot",
        fontsize=10)
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Validation grid → {out_path}")


# ---------------------------------------------------------------------------
# Save raw images + COCO JSON per cluster
# ---------------------------------------------------------------------------

def save_raw_datasets(records_by_cluster: dict,
                      coco_meta_per_split: dict,
                      out_base: Path):
    """
    For each cluster and each split write:
        pklot_parking{c}/raw/{split}/
            _annotations.coco.json
            *.jpg   (original 640x640 files)
    """
    folder_to_split = {v: k for k, v in SPLITS.items()}   # "valid" → "val"

    for c, records in records_by_cluster.items():
        # Group by original zip folder ("train" / "valid" / "test")
        by_folder: dict = defaultdict(list)
        for r in records:
            by_folder[r["split"]].append(r)

        for folder, recs in by_folder.items():
            split_key = folder_to_split.get(folder, folder)
            out_dir = out_base / f"pklot_parking{c}" / "raw" / folder
            out_dir.mkdir(parents=True, exist_ok=True)

            # Set of image_ids in this cluster+split
            ids_in_cluster = {r["image_id"] for r in recs}

            # Build filtered COCO JSON
            orig = coco_meta_per_split[folder]
            filtered_images = [
                img for img in orig["images"]
                if img["id"] in ids_in_cluster
            ]
            filtered_anns = [
                a for a in orig["annotations"]
                if a["image_id"] in ids_in_cluster
            ]
            coco_out = {
                "info":        orig.get("info", {}),
                "licenses":    orig.get("licenses", []),
                "categories":  orig["categories"],
                "images":      filtered_images,
                "annotations": filtered_anns,
            }
            coco_path = out_dir / "_annotations.coco.json"
            with open(coco_path, "w") as f:
                json.dump(coco_out, f)

            # Write raw image bytes
            for r in recs:
                img_path = out_dir / r["fname"]
                img_path.write_bytes(r["raw_bytes"])

            print(f"    cluster={c}  {split_key:5s}  "
                  f"{len(recs):4d} images + COCO JSON → {out_dir}")


# ---------------------------------------------------------------------------
# Save .pt files (MInCam training format)
# ---------------------------------------------------------------------------

def save_pt_datasets(records_by_cluster: dict, out_base: Path,
                     img_sizes: list[int]):
    """
    For every requested resolution, decode raw_bytes and save .pt files.
    Decoding once per resolution avoids keeping all resized images in memory.
    """
    folder_to_split = {v: k for k, v in SPLITS.items()}

    # Pre-group by (cluster, split) once — shared across all sizes
    by_cluster_split: dict = {}
    for c, records in records_by_cluster.items():
        by_split: dict = defaultdict(list)
        for r in records:
            by_split[folder_to_split.get(r["split"], r["split"])].append(r)
        by_cluster_split[c] = by_split

    for img_size in img_sizes:
        print(f"\n  Resolution {img_size}x{img_size} …")
        for c, by_split in by_cluster_split.items():
            pt_dir = out_base / f"pklot_parking{c}" / f"{img_size}x{img_size}"
            pt_dir.mkdir(parents=True, exist_ok=True)

            for split_key, recs in by_split.items():
                imgs = [
                    np.array(
                        Image.open(io.BytesIO(r["raw_bytes"]))
                             .convert("L")
                             .resize((img_size, img_size),
                                     Image.Resampling.BILINEAR),
                        dtype=np.uint8
                    )
                    for r in recs
                ]
                imgs_t   = torch.from_numpy(np.stack(imgs, axis=0))
                counts_t = torch.tensor(
                    [r["car_count"] for r in recs], dtype=torch.int64)

                payload = {"imgs": imgs_t, "labels": {"car_count": counts_t}}
                torch.save(payload, pt_dir / f"{split_key}.pt")

                print(f"    c={c}  {split_key:5s}  "
                      f"count [{counts_t.min().item()}-{counts_t.max().item()}]"
                      f"  mean={counts_t.float().mean().item():.1f}"
                      f"  n={len(recs):4d}")


# ---------------------------------------------------------------------------
# YAML config generation
# ---------------------------------------------------------------------------

YAML_TEMPLATE = """\
global_options:
- exp_prefix: pklot_parking{c}_{sz}x{sz}
- dataset_name: pklot_parking{c}
- label_select: car_count
- hidden_layer_sizes:
  - 128
- hidden_layer_counts:
  - 2
- mask_init_method:
  - random
- regression_loss: True
- simulate_pd_area_blur: False
- simulate_directivity: False
- mincam_sensor_gain: 0.0012243347290119763
- mincam_sensor_saturation_val: 3.2
- mincam_sensor_n_bits: 12
- mincam_read_noise_std: 0.000250
- mask_blur_kernel_sigma: [0]
- mask_min_value: 0.0
- mask_max_value: 1.0
- model_vert_fov: 70
- model_horiz_fov: 70
- train_augmentations: True
- batch_size:
  - 128
- jobs_per_gpu: 1

0:
- model_type: mincam
- epochs: 6000
- lrs:
  - !!float 5e-4
- cam_sizes: [1, 2, 4, 8]
- img_sizes: [[{sz}, {sz}], [{sz}, {sz}], [{sz}, {sz}], [{sz}, {sz}]]
- checkpoint_every_n_epochs: 10
- checkpoint_minibatches_until: -1
- early_stop_epochs: 200

1:
- model_type: baseline
- epochs: 6000
- lrs:
  - !!float 5e-4
- cam_sizes: [[{sz}, {sz}]]
- img_sizes: [[{sz}, {sz}]]
- checkpoint_every_n_epochs: 10
- checkpoint_minibatches_until: -1
- early_stop_epochs: 500
"""


def save_yaml_configs(img_sizes: list[int], configs_dir: Path):
    configs_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for c in range(N_CLUSTERS):
        for sz in img_sizes:
            content = YAML_TEMPLATE.format(c=c, sz=sz)
            fname = configs_dir / f"pklot_parking{c}_{sz}x{sz}.yml"
            fname.write_text(content)
            saved.append(fname.name)
    print(f"  {len(saved)} YAML configs → {configs_dir}")
    for name in saved:
        print(f"    {name}")


# ---------------------------------------------------------------------------
# Mapping file
# ---------------------------------------------------------------------------

def save_mapping(records: list, cluster_ids: np.ndarray, out_path: Path):
    mapping = {r["fname"]: int(cluster_ids[i]) for i, r in enumerate(records)}
    with open(out_path, "w") as f:
        json.dump(mapping, f)
    print(f"  Filename→cluster mapping → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

DEFAULT_SIZES = [16, 32, 64, 128, 360, 640]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES,
                        help="Output image sizes in pixels (default: 16 32 64 128 360 640)")
    parser.add_argument("--zip", type=Path,
                        default=Path("datasets/pklot-dataset.zip"),
                        help="Path to pklot-dataset.zip")
    parser.add_argument("--grid-samples", type=int, default=8,
                        help="Columns in the validation grid (default 8)")
    args = parser.parse_args()

    if not args.zip.exists():
        print(f"ERROR: {args.zip} not found.")
        raise SystemExit(1)

    out_base     = args.zip.parent
    configs_dir  = out_base.parent / "data" / "exp_configs"
    grid_path    = out_base / "pklot_parking_clusters.png"
    map_path     = out_base / "pklot_parking_mapping.json"

    print(f"Sizes to generate: {args.sizes}")
    print(f"Loading images from {args.zip} …")
    all_records: list = []
    coco_meta: dict   = {}

    # img_size arg to _load_split is unused for resizing now (raw_bytes kept)
    # pass a dummy value; the field is only used for the removed `img` field
    with zipfile.ZipFile(args.zip) as zf:
        for split_key, folder in SPLITS.items():
            print(f"  {split_key} ({folder}/) …")
            recs, coco_data = _load_split(zf, folder, img_size=0)
            coco_meta[folder] = coco_data
            all_records.extend(recs)
            print(f"    {len(recs)} images loaded")

    print(f"\nTotal images: {len(all_records)}")

    print("\nClustering …")
    cluster_ids = cluster_records(all_records)

    records_by_cluster: dict = defaultdict(list)
    for i, r in enumerate(all_records):
        records_by_cluster[int(cluster_ids[i])].append(r)

    print("\nCluster sizes:")
    for c in range(N_CLUSTERS):
        print(f"  Cluster {c}: {len(records_by_cluster[c])} images")

    print("\nSaving validation grid …")
    save_validation_grid(records_by_cluster, grid_path, args.grid_samples)

    print("\nSaving filename→cluster mapping …")
    save_mapping(all_records, cluster_ids, map_path)

    print("\nSaving raw images + COCO JSONs …")
    save_raw_datasets(records_by_cluster, coco_meta, out_base)

    print("\nSaving .pt datasets for all resolutions …")
    save_pt_datasets(records_by_cluster, out_base, args.sizes)

    print("\nGenerating YAML experiment configs …")
    save_yaml_configs(args.sizes, configs_dir)

    print("\nDone.")
    print(f"  Raw images + COCO:  datasets/pklot_parking{{0,1,2}}/raw/")
    print(f"  .pt datasets:       datasets/pklot_parking{{0,1,2}}/{{sz}}x{{sz}}/")
    print(f"  YAML configs:       data/exp_configs/pklot_parking{{0,1,2}}_{{sz}}x{{sz}}.yml")
    print(f"  Validation grid:    {grid_path}")


if __name__ == "__main__":
    main()
