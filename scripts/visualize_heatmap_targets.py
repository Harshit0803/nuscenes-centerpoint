"""Visualize Gaussian heatmap targets overlaid on BEV point cloud.

Key Phase 1 sanity check: Gaussian blobs must be centered exactly on GT box centers,
radius proportional to box size, separate channel per class.

Produces a 2x2 figure per sample:
  Top-left:     BEV point cloud + GT boxes (same as visualize_gt_bev)
  Top-right:    Max heatmap across classes overlaid on BEV
  Bottom-left:  Per-class heatmap channels as colored overlays
  Bottom-right: reg_mask visualization (dots at GT center pixels)

Also prints diagnostic stats per sample:
  - GT box count per class
  - Offset min/max/mean (asserted in [0, 1))
  - reg_mask pixel count vs GT box count
  - Gaussian radius per object

Usage:
    python scripts/visualize_heatmap_targets.py --dataroot /home/harshit/nuScenes_data --sample-idx 0
    python scripts/visualize_heatmap_targets.py --dataroot /home/harshit/nuScenes_data --num-samples 5
"""
import matplotlib
matplotlib.use("Agg")

import argparse
import math
import os

import matplotlib.pyplot as plt
import numpy as np

from nuscenes_centerpoint.data.box_utils import boxes_to_corners_2d
from nuscenes_centerpoint.data.class_mapping import CLASSES, NUM_CLASSES
from nuscenes_centerpoint.data.nuscenes_dataset import NuScenesPointPillarsDataset
from nuscenes_centerpoint.preprocess.heatmap_assigner import (
    HM_CELL_SIZE,
    HM_H,
    HM_W,
    X_MAX,
    X_MIN,
    Y_MAX,
    Y_MIN,
    assign_heatmap_targets,
    gaussian_radius,
)

# Per-class colors (RGB tuples for overlay blending)
CLASS_COLORS_RGB: dict[str, tuple[float, float, float]] = {
    "car": (0.0, 1.0, 0.0),           # green
    "pedestrian": (1.0, 0.0, 0.0),    # red
    "barrier": (0.0, 0.53, 1.0),      # blue
    "truck": (1.0, 0.53, 0.0),        # orange
}

# Matplotlib line colors (hex) matching GT box plotting
CLASS_COLORS_HEX: dict[str, str] = {
    "car": "#00FF00",
    "pedestrian": "#FF0000",
    "barrier": "#0088FF",
    "truck": "#FF8800",
}

# Subsample limit for plotting speed
MAX_PLOT_PTS: int = 50_000

# BEV spatial extent for imshow alignment
BEV_EXTENT: list[float] = [X_MIN, X_MAX, Y_MIN, Y_MAX]


def _subsample_points(points: np.ndarray) -> np.ndarray:
    """Subsample points if exceeding MAX_PLOT_PTS."""
    if len(points) > MAX_PLOT_PTS:
        idx = np.random.choice(len(points), MAX_PLOT_PTS, replace=False)
        return points[idx]
    return points


def _draw_gt_boxes_on_ax(
    ax: plt.Axes,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
) -> None:
    """Draw oriented GT boxes with heading arrows on an axes."""
    if len(gt_boxes) == 0:
        return
    corners = boxes_to_corners_2d(gt_boxes)  # (M, 4, 2)
    for i in range(len(gt_boxes)):
        cls_name = CLASSES[gt_labels[i]]
        color = CLASS_COLORS_HEX.get(cls_name, "#FFFFFF")

        polygon = plt.Polygon(
            corners[i], fill=False,
            edgecolor=color, linewidth=1.5,
        )
        ax.add_patch(polygon)

        cx, cy = gt_boxes[i, 0], gt_boxes[i, 1]
        yaw = gt_boxes[i, 6]
        arrow_len = gt_boxes[i, 3] * 0.4
        ax.annotate(
            "",
            xy=(cx + arrow_len * np.cos(yaw), cy + arrow_len * np.sin(yaw)),
            xytext=(cx, cy),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.5),
        )


def _format_bev_ax(ax: plt.Axes, title: str) -> None:
    """Apply common BEV axes formatting."""
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_aspect("equal")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.3)


def print_diagnostics(
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    targets: dict[str, np.ndarray],
) -> None:
    """Print diagnostic stats for heatmap target sanity checking.

    Args:
        gt_boxes: (M, 7) float32 -- GT boxes in lidar frame.
        gt_labels: (M,) int64 -- class indices.
        targets: Dict from assign_heatmap_targets().
    """
    print("  --- Heatmap target diagnostics ---")

    # Per-class GT counts
    for cls_idx, cls_name in enumerate(CLASSES):
        count = int(np.sum(gt_labels == cls_idx))
        if count > 0:
            print(f"  {cls_name}: {count} GT boxes")

    # Offset stats (should be in [0, 1))
    offset = targets["offset"]           # (2, H, W)
    reg_mask = targets["reg_mask"]       # (H, W)
    mask_pixels = int(reg_mask.sum())
    print(f"  reg_mask pixels: {mask_pixels} (expected: {len(gt_boxes)} GT boxes)")

    if mask_pixels > 0:
        mask_bool = reg_mask.astype(bool)
        off_x = offset[0][mask_bool]
        off_y = offset[1][mask_bool]
        print(f"  offset_x -- min: {off_x.min():.4f}, max: {off_x.max():.4f}, mean: {off_x.mean():.4f}")
        print(f"  offset_y -- min: {off_y.min():.4f}, max: {off_y.max():.4f}, mean: {off_y.mean():.4f}")

        # Assert sub-pixel range
        if off_x.max() >= 1.0 or off_y.max() >= 1.0:
            print("  WARNING: offset values >= 1.0 detected! Sub-pixel invariant violated.")
        if off_x.min() < 0.0 or off_y.min() < 0.0:
            print("  WARNING: offset values < 0.0 detected! Sub-pixel invariant violated.")

    # Gaussian radius per object
    print("  Gaussian radii (heatmap pixels):")
    for i in range(len(gt_boxes)):
        dx, dy = float(gt_boxes[i, 3]), float(gt_boxes[i, 4])
        w_hm = dx / HM_CELL_SIZE
        h_hm = dy / HM_CELL_SIZE
        radius = max(1, gaussian_radius((h_hm, w_hm)))
        cls_name = CLASSES[gt_labels[i]]
        print(f"    obj {i} ({cls_name}): dx={dx:.1f}m, dy={dy:.1f}m -> radius={radius}px")

    # Heatmap peak stats
    heatmap = targets["heatmap"]  # (C, H, W)
    for cls_idx, cls_name in enumerate(CLASSES):
        hm_cls = heatmap[cls_idx]
        peak_val = hm_cls.max()
        if peak_val > 0:
            print(f"  heatmap[{cls_name}] max: {peak_val:.4f}, nonzero pixels: {int((hm_cls > 0).sum())}")


def visualize_sample(
    idx: int,
    points: np.ndarray,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    meta: dict,
    save_path: str,
) -> None:
    """Generate 2x2 heatmap target visualization for one sample.

    Args:
        idx: Sample index (for labeling).
        points: (N, 4) float32 -- x, y, z, intensity.
        gt_boxes: (M, 7) float32 -- GT boxes.
        gt_labels: (M,) int64 -- class indices.
        meta: Metadata dict from dataset.
        save_path: Output path for the figure.
    """
    # Generate heatmap targets
    targets = assign_heatmap_targets(gt_boxes, gt_labels)
    heatmap = targets["heatmap"]     # (C, H, W)
    reg_mask = targets["reg_mask"]   # (H, W)

    # Print diagnostics
    print_diagnostics(gt_boxes, gt_labels, targets)

    # Subsample points for plotting
    plot_pts = _subsample_points(points)

    fig, axes = plt.subplots(2, 2, figsize=(20, 20))

    suptitle = (
        f"Sample {idx} | {meta['scene_name']} | "
        f"token: {meta['sample_token'][:8]}... | "
        f"{meta['num_gt_boxes']} GT boxes"
    )
    fig.suptitle(suptitle, fontsize=13)

    # ---- Panel 1 (top-left): BEV point cloud + GT boxes ----
    ax1 = axes[0, 0]
    ax1.scatter(
        plot_pts[:, 0], plot_pts[:, 1],
        c=plot_pts[:, 2], cmap="viridis",
        s=0.3, alpha=0.5,
    )
    _draw_gt_boxes_on_ax(ax1, gt_boxes, gt_labels)

    # Legend with per-class counts
    legend_handles = []
    for cls_idx, cls_name in enumerate(CLASSES):
        color = CLASS_COLORS_HEX.get(cls_name, "#FFFFFF")
        count = int(np.sum(gt_labels == cls_idx)) if len(gt_labels) > 0 else 0
        handle = plt.Line2D(
            [0], [0], color=color, linewidth=2, label=f"{cls_name} ({count})",
        )
        legend_handles.append(handle)
    ax1.legend(handles=legend_handles, loc="upper right", fontsize=9)
    _format_bev_ax(ax1, "BEV Point Cloud + GT Boxes")

    # ---- Panel 2 (top-right): Max heatmap across classes overlaid on BEV ----
    ax2 = axes[0, 1]
    ax2.scatter(
        plot_pts[:, 0], plot_pts[:, 1],
        c="gray", s=0.2, alpha=0.3,
    )
    hm_max = heatmap.max(axis=0)  # (H, W) -- max across classes
    ax2.imshow(
        hm_max,
        extent=BEV_EXTENT,
        origin="lower",
        cmap="hot",
        alpha=0.7,
        vmin=0.0, vmax=1.0,
    )
    _draw_gt_boxes_on_ax(ax2, gt_boxes, gt_labels)
    _format_bev_ax(ax2, "Max Heatmap (all classes) + GT Boxes")

    # ---- Panel 3 (bottom-left): Per-class heatmap colored overlays ----
    ax3 = axes[1, 0]
    ax3.scatter(
        plot_pts[:, 0], plot_pts[:, 1],
        c="gray", s=0.2, alpha=0.3,
    )

    # Composite RGBA overlay: each class gets its own color
    overlay = np.zeros((HM_H, HM_W, 4), dtype=np.float32)
    for cls_idx, cls_name in enumerate(CLASSES):
        hm_cls = heatmap[cls_idx]  # (H, W)
        if hm_cls.max() == 0:
            continue
        r, g, b = CLASS_COLORS_RGB.get(cls_name, (1.0, 1.0, 1.0))
        # Additive blending: alpha = heatmap value
        overlay[:, :, 0] = np.maximum(overlay[:, :, 0], hm_cls * r)
        overlay[:, :, 1] = np.maximum(overlay[:, :, 1], hm_cls * g)
        overlay[:, :, 2] = np.maximum(overlay[:, :, 2], hm_cls * b)
        overlay[:, :, 3] = np.maximum(overlay[:, :, 3], hm_cls)

    ax3.imshow(
        overlay,
        extent=BEV_EXTENT,
        origin="lower",
    )

    # Per-class legend
    cls_handles = []
    for cls_idx, cls_name in enumerate(CLASSES):
        color = CLASS_COLORS_HEX.get(cls_name, "#FFFFFF")
        if heatmap[cls_idx].max() > 0:
            cls_handles.append(
                plt.Line2D([0], [0], color=color, linewidth=3, label=cls_name),
            )
    if cls_handles:
        ax3.legend(handles=cls_handles, loc="upper right", fontsize=9)
    _format_bev_ax(ax3, "Per-Class Heatmap Overlays")

    # ---- Panel 4 (bottom-right): reg_mask (GT center pixel locations) ----
    ax4 = axes[1, 1]
    ax4.scatter(
        plot_pts[:, 0], plot_pts[:, 1],
        c="gray", s=0.2, alpha=0.3,
    )

    # Plot dots at reg_mask locations (GT center pixels in BEV coords)
    mask_ys, mask_xs = np.where(reg_mask > 0)  # row=y, col=x in heatmap
    if len(mask_xs) > 0:
        # Convert heatmap pixel coords back to meters
        bev_x = mask_xs * HM_CELL_SIZE + X_MIN + HM_CELL_SIZE / 2.0
        bev_y = mask_ys * HM_CELL_SIZE + Y_MIN + HM_CELL_SIZE / 2.0
        ax4.scatter(bev_x, bev_y, c="red", s=50, marker="x", linewidths=2, zorder=5)

    _draw_gt_boxes_on_ax(ax4, gt_boxes, gt_labels)
    _format_bev_ax(
        ax4,
        f"reg_mask ({int(reg_mask.sum())} pixels = GT center locations)",
    )

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {save_path}")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize Gaussian heatmap targets on BEV",
    )
    parser.add_argument("--dataroot", type=str, default="/home/harshit/nuScenes_data")
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument(
        "--sample-idx", type=int, default=None,
        help="Visualize a single sample by index",
    )
    parser.add_argument(
        "--num-samples", type=int, default=3,
        help="Number of random samples to visualize",
    )
    parser.add_argument(
        "--save-dir", type=str, default="outputs/heatmap_viz",
        help="Directory to save plots",
    )
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    print(f"Loading nuScenes {args.version} from {args.dataroot}...")
    dataset = NuScenesPointPillarsDataset(
        dataroot=args.dataroot,
        version=args.version,
        split=args.split,
    )
    print(f"Dataset: {len(dataset)} samples ({args.split})")

    if args.sample_idx is not None:
        indices = [args.sample_idx]
    else:
        indices = np.random.choice(
            len(dataset), min(args.num_samples, len(dataset)), replace=False,
        ).tolist()

    for idx in indices:
        sample = dataset[idx]
        points = sample["points"].numpy()
        gt_boxes = sample["gt_boxes"].numpy()
        gt_labels = sample["gt_labels"].numpy()
        meta = sample["metadata"]

        print(f"\nSample {idx} ({meta['scene_name']}):")
        print(f"  Points: {points.shape}")
        print(f"  GT boxes: {gt_boxes.shape}")

        save_path = os.path.join(args.save_dir, f"heatmap_targets_{idx:04d}.png")
        visualize_sample(idx, points, gt_boxes, gt_labels, meta, save_path)

    print(f"\nDone. Saved {len(indices)} plots to {args.save_dir}/")


if __name__ == "__main__":
    main()
