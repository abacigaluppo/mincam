"""
Generate an evaluation report for a trained MInCam / Baseline model.

Usage
-----
    python report.py --run <exp_name> --split <train|val|test> [--epoch <N>]

Arguments
---------
    --run     Experiment name, e.g. pklot_parking0_64x64-128x2-lr-5e-04-64x64-m4_mincam
    --split   Dataset split to evaluate: train | val | test
    --epoch   Checkpoint epoch (default: latest available)
    --out     Output directory (default: data/models/<run>/reports/<split>/)
    --device  PyTorch device (default: cuda:0 if available, else cpu)

Outputs
-------
    predictions.csv        – index, expected, predicted (+ correct for classifiers)
    regression_plot.png    – scatter + y=x + linear fit, annotated with metrics
    confusion_matrix.png   – heatmap with counts and row-normalised recall
    class_counts.png       – TP / TN / FP / FN bar chart with percentages
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import stats

import main
import constants
from training.datasets import (
    processed_dataset_path_from_dname,
    dataset_from_file,
    create_dataloader_synchronous,
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_split(model_options, dataset_options, train_options, split: str):
    img_size     = dataset_options["img_size"]
    label_select = dataset_options["label_select"]
    dataset_name = dataset_options["dataset_name"]
    device       = train_options["device"]
    batch_size   = dataset_options["batch_size"]

    ds_path = processed_dataset_path_from_dname(dataset_name, img_size)
    pt_path = ds_path / f"{split}.pt"

    if not pt_path.exists():
        print(f"ERROR: {pt_path} not found.")
        sys.exit(1)

    dataset = dataset_from_file(pt_path, label_select, device,
                                shuffle=False, pin_memory=False)
    loader  = create_dataloader_synchronous(dataset, batch_size, drop_last=False)
    print(f"  Loaded {len(dataset)} samples from {pt_path}")
    return loader


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_inference(model, loader, device, regression: bool):
    model.eval()
    preds_list, gt_list = [], []

    for x, y in loader:
        x = x.to(device)
        out = model(x)

        if regression:
            preds_list.append(out.squeeze().cpu())
        else:
            preds_list.append(out.argmax(dim=1).cpu())

        if y.ndim > 1:
            y = y.argmax(1)
        gt_list.append(y.cpu())

    preds = torch.cat(preds_list).float().numpy()
    gt    = torch.cat(gt_list).float().numpy()
    return preds, gt


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def save_csv(gt, preds, regression: bool, out_path: Path):
    import csv
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        if regression:
            writer.writerow(["index", "expected", "predicted", "error"])
            for i, (e, p) in enumerate(zip(gt, preds)):
                writer.writerow([i, float(e), float(p), float(p - e)])
        else:
            writer.writerow(["index", "expected", "predicted", "correct"])
            for i, (e, p) in enumerate(zip(gt, preds)):
                writer.writerow([i, int(e), int(p), int(e) == int(p)])
    print(f"  CSV → {out_path}")


# ---------------------------------------------------------------------------
# Regression plot
# ---------------------------------------------------------------------------

def plot_regression(gt, preds, out_path: Path):
    rmse = float(np.sqrt(np.mean((preds - gt) ** 2)))
    mae  = float(np.mean(np.abs(preds - gt)))
    r2   = float(stats.pearsonr(gt, preds).statistic ** 2)
    slope, intercept, r_val, *_ = stats.linregress(gt, preds)

    fig, ax = plt.subplots(figsize=(7, 6))

    # Scatter with density colour
    ax.scatter(gt, preds, alpha=0.35, s=12, color="steelblue",
               linewidths=0, label="Samples")

    # Perfect prediction line
    lo, hi = min(gt.min(), preds.min()), max(gt.max(), preds.max())
    margin = (hi - lo) * 0.05
    ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin],
            color="grey", linestyle="--", linewidth=1.2, label="Perfect (y=x)")

    # Linear regression fit
    x_fit = np.linspace(lo - margin, hi + margin, 200)
    ax.plot(x_fit, slope * x_fit + intercept,
            color="crimson", linewidth=1.8,
            label=f"Fit  (slope={slope:.2f})")

    ax.set_xlim(lo - margin, hi + margin)
    ax.set_ylim(lo - margin, hi + margin)
    ax.set_xlabel("Expected", fontsize=12)
    ax.set_ylabel("Predicted", fontsize=12)
    ax.set_title("Predicted vs Expected", fontsize=13)
    ax.legend(fontsize=9)

    # Metrics box
    metrics_text = f"RMSE = {rmse:.3f}\nMAE  = {mae:.3f}\nR²   = {r2:.3f}"
    ax.text(0.04, 0.96, metrics_text, transform=ax.transAxes,
            fontsize=9, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="grey", alpha=0.8))

    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"  Regression plot → {out_path}")
    print(f"    RMSE={rmse:.3f}  MAE={mae:.3f}  R²={r2:.3f}")


# ---------------------------------------------------------------------------
# Classification plots
# ---------------------------------------------------------------------------

def _confusion_counts(gt, preds, n_classes):
    mat = np.zeros((n_classes, n_classes), dtype=int)
    for g, p in zip(gt.astype(int), preds.astype(int)):
        mat[g, p] += 1
    return mat


def plot_confusion_matrix(gt, preds, out_path: Path):
    classes   = sorted(np.unique(np.concatenate([gt, preds])).astype(int))
    n         = len(classes)
    mat       = _confusion_counts(gt, preds, n)
    mat_norm  = mat.astype(float) / mat.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(max(4, n * 1.2 + 1), max(4, n * 1.2)))

    im = ax.imshow(mat_norm, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label="Row-normalised recall")

    for i in range(n):
        for j in range(n):
            color = "white" if mat_norm[i, j] > 0.6 else "black"
            ax.text(j, i,
                    f"{mat[i,j]}\n({mat_norm[i,j]:.0%})",
                    ha="center", va="center", fontsize=9, color=color)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([str(c) for c in classes])
    ax.set_yticklabels([str(c) for c in classes])
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Expected", fontsize=11)
    ax.set_title("Confusion Matrix", fontsize=12)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"  Confusion matrix → {out_path}")


def plot_class_counts(gt, preds, out_path: Path):
    """Bar chart of TP / TN / FP / FN (binary) or per-class accuracy (multi)."""
    classes = sorted(np.unique(np.concatenate([gt, preds])).astype(int))

    if len(classes) == 2:
        # Binary: TP / TN / FP / FN
        pos = classes[1]
        neg = classes[0]
        TP = int(((preds == pos) & (gt == pos)).sum())
        TN = int(((preds == neg) & (gt == neg)).sum())
        FP = int(((preds == pos) & (gt == neg)).sum())
        FN = int(((preds == neg) & (gt == pos)).sum())
        total = TP + TN + FP + FN

        labels = ["TP", "TN", "FP", "FN"]
        counts = [TP, TN, FP, FN]
        colors = ["#4CAF50", "#2196F3", "#FF5722", "#FF9800"]

        fig, ax = plt.subplots(figsize=(6, 4.5))
        bars = ax.bar(labels, counts, color=colors, edgecolor="white", width=0.55)
        for bar, cnt in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + total * 0.005,
                    f"{cnt}\n({cnt/total:.1%})",
                    ha="center", va="bottom", fontsize=10)

        accuracy  = (TP + TN) / total
        precision = TP / max(TP + FP, 1)
        recall    = TP / max(TP + FN, 1)
        f1        = 2 * precision * recall / max(precision + recall, 1e-9)

        metrics = (f"Accuracy  = {accuracy:.3f}\n"
                   f"Precision = {precision:.3f}\n"
                   f"Recall    = {recall:.3f}\n"
                   f"F1        = {f1:.3f}")
        ax.text(0.97, 0.97, metrics, transform=ax.transAxes,
                fontsize=9, va="top", ha="right",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                          edgecolor="grey", alpha=0.8))

        ax.set_ylabel("Count", fontsize=11)
        ax.set_title("Classification Results", fontsize=12)
        ax.set_ylim(0, max(counts) * 1.22)
        print(f"    Accuracy={accuracy:.3f}  Precision={precision:.3f}  "
              f"Recall={recall:.3f}  F1={f1:.3f}")

    else:
        # Multi-class: per-class accuracy bars
        per_class_acc = []
        for c in classes:
            mask = gt == c
            per_class_acc.append((preds[mask] == c).mean() if mask.any() else 0.0)

        fig, ax = plt.subplots(figsize=(max(6, len(classes) * 0.7), 4.5))
        ax.bar([str(c) for c in classes], per_class_acc,
               color="steelblue", edgecolor="white")
        ax.set_ylim(0, 1.15)
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))
        ax.set_xlabel("Class", fontsize=11)
        ax.set_ylabel("Per-class accuracy", fontsize=11)
        ax.set_title("Per-class Accuracy", fontsize=12)
        for i, (c, acc) in enumerate(zip(classes, per_class_acc)):
            ax.text(i, acc + 0.02, f"{acc:.1%}", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"  Class counts → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main_report():
    parser = argparse.ArgumentParser(description="MInCam evaluation report")
    parser.add_argument("--run",    required=True,
                        help="Experiment name (folder under data/models/)")
    parser.add_argument("--split",  required=True, choices=["train", "val", "test"],
                        help="Dataset split to evaluate")
    parser.add_argument("--epoch",  type=int, default=None,
                        help="Checkpoint epoch (default: latest)")
    parser.add_argument("--out",    type=Path, default=None,
                        help="Output directory (default: data/models/<run>/reports/<split>/)")
    parser.add_argument("--device", type=str, default=None,
                        help="PyTorch device (default: cuda:0 if available, else cpu)")
    args = parser.parse_args()

    # Output directory
    out_dir = args.out or (constants.MODEL_PATH / args.run / "reports" / args.split)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"\nLoading model: {args.run}  epoch={args.epoch or 'latest'}")
    model, model_options, train_options, dataset_options = \
        main.load_model(args.run, args.epoch)

    # Override device if requested
    if args.device:
        device = torch.device(args.device)
        train_options["device"] = device
        model = model.to(device)
    else:
        device = train_options["device"]

    regression = train_options["regression_loss"]
    print(f"  Task: {'regression' if regression else 'classification'}")
    print(f"  img_size: {dataset_options['img_size']}")
    print(f"  label: {dataset_options['label_select']}")

    # Load split
    print(f"\nLoading split: {args.split}")
    loader = load_split(model_options, dataset_options, train_options, args.split)

    # Inference
    print("\nRunning inference …")
    preds, gt = run_inference(model, loader, device, regression)

    # CSV
    csv_path = out_dir / "predictions.csv"
    save_csv(gt, preds, regression, csv_path)

    # Plots
    print("\nGenerating plots …")
    if regression:
        plot_regression(gt, preds, out_dir / "regression_plot.png")
    else:
        plot_confusion_matrix(gt, preds, out_dir / "confusion_matrix.png")
        plot_class_counts(gt, preds, out_dir / "class_counts.png")

    print(f"\nAll outputs saved to: {out_dir}")


if __name__ == "__main__":
    main_report()
