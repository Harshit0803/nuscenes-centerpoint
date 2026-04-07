"""Export CenterPoint training loss curves from TensorBoard event files to PNG.

Reads all scalar tags from a `runs/<run_name>` directory and produces a set of
PNG plots:
  - total_loss_train_vs_val.png   (train + val on one axes)
  - components_train.png          (heatmap/offset/wlh/yaw, train only)
  - components_val.png            (heatmap/offset/wlh/yaw, val only)
  - lr_schedule.png               (optional, if `lr` scalar present)

Usage:
    python scripts/export_loss_curves.py --run-dir runs/full_v1 \
        --output-dir outputs/loss_curves
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


# --- Canonical tag names used by train.py ---
TRAIN_TOTAL_TAG = "epoch/total_loss"
VAL_TOTAL_TAG = "val/total_loss"
TRAIN_HM_TAG = "epoch/heatmap_loss"
TRAIN_OFF_TAG = "epoch/offset_loss"
TRAIN_WLH_TAG = "epoch/wlh_loss"
TRAIN_YAW_TAG = "epoch/yaw_loss"
VAL_HM_TAG = "val/heatmap_loss"
VAL_OFF_TAG = "val/offset_loss"
VAL_WLH_TAG = "val/wlh_loss"
VAL_YAW_TAG = "val/yaw_loss"
LR_TAG = "step/lr"
RATIO_TAG = "monitor/train_val_ratio"

FIG_WIDTH_IN = 10.0
FIG_HEIGHT_IN = 6.0
DPI = 140


def load_scalar(ea: EventAccumulator, tag: str) -> tuple[list[int], list[float]]:
    """Return (steps, values) for a scalar tag. Empty lists if missing."""
    if tag not in ea.Tags().get("scalars", []):
        return [], []
    events = ea.Scalars(tag)
    return [e.step for e in events], [e.value for e in events]


def plot_line(
    ax: plt.Axes,
    xs: list[int],
    ys: list[float],
    label: str,
    color: str,
    linestyle: str = "-",
) -> None:
    if not xs:
        return
    ax.plot(xs, ys, label=label, color=color, linestyle=linestyle, linewidth=1.8)


def plot_train_vs_val(ea: EventAccumulator, out_path: Path) -> None:
    """Combined train/val total loss on log y scale."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), dpi=DPI)
    tx, ty = load_scalar(ea, TRAIN_TOTAL_TAG)
    vx, vy = load_scalar(ea, VAL_TOTAL_TAG)
    plot_line(ax, tx, ty, "train", "#1f77b4")
    plot_line(ax, vx, vy, "val", "#d62728")
    ax.set_xlabel("epoch")
    ax.set_ylabel("total loss")
    ax.set_yscale("log")
    ax.set_title("CenterPoint total loss — train vs val (log scale)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


def plot_components(
    ea: EventAccumulator,
    tags: dict[str, str],
    title: str,
    out_path: Path,
) -> None:
    """Four-component loss breakdown on a single axes."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), dpi=DPI)
    colors = {
        "heatmap": "#1f77b4",
        "offset": "#2ca02c",
        "wlh": "#ff7f0e",
        "yaw": "#9467bd",
    }
    for name, tag in tags.items():
        xs, ys = load_scalar(ea, tag)
        plot_line(ax, xs, ys, name, colors[name])
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


def plot_lr(ea: EventAccumulator, out_path: Path) -> None:
    xs, ys = load_scalar(ea, LR_TAG)
    if not xs:
        print(f"  skipped {out_path} (no {LR_TAG} tag)")
        return
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), dpi=DPI)
    plot_line(ax, xs, ys, "lr", "#8c564b")
    ax.set_xlabel("step")
    ax.set_ylabel("learning rate")
    ax.set_title("OneCycleLR schedule (actual)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


def plot_ratio(ea: EventAccumulator, out_path: Path) -> None:
    xs, ys = load_scalar(ea, RATIO_TAG)
    if not xs:
        print(f"  skipped {out_path} (no {RATIO_TAG} tag)")
        return
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), dpi=DPI)
    plot_line(ax, xs, ys, "val/train", "#e377c2")
    ax.set_xlabel("epoch")
    ax.set_ylabel("val/train loss ratio")
    ax.set_yscale("log")
    ax.set_title("Train/val divergence ratio (log scale)")
    ax.grid(True, which="both", alpha=0.3)
    ax.axhline(1.0, color="k", linestyle="--", alpha=0.5, label="parity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="TensorBoard run directory (e.g. runs/full_v1)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write PNGs into (created if missing)",
    )
    args = parser.parse_args()

    if not args.run_dir.exists():
        raise FileNotFoundError(f"run_dir does not exist: {args.run_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading TB events from {args.run_dir}...")
    ea = EventAccumulator(str(args.run_dir), size_guidance={"scalars": 0})
    ea.Reload()
    available = ea.Tags().get("scalars", [])
    print(f"  {len(available)} scalar tags found")

    plot_train_vs_val(ea, args.output_dir / "total_loss_train_vs_val.png")
    plot_components(
        ea,
        {
            "heatmap": TRAIN_HM_TAG,
            "offset": TRAIN_OFF_TAG,
            "wlh": TRAIN_WLH_TAG,
            "yaw": TRAIN_YAW_TAG,
        },
        "CenterPoint train loss components (log scale)",
        args.output_dir / "components_train.png",
    )
    plot_components(
        ea,
        {
            "heatmap": VAL_HM_TAG,
            "offset": VAL_OFF_TAG,
            "wlh": VAL_WLH_TAG,
            "yaw": VAL_YAW_TAG,
        },
        "CenterPoint val loss components (log scale)",
        args.output_dir / "components_val.png",
    )
    plot_lr(ea, args.output_dir / "lr_schedule.png")
    plot_ratio(ea, args.output_dir / "train_val_ratio.png")

    print("Done.")


if __name__ == "__main__":
    main()
