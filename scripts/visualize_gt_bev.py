"""Visualize ground truth boxes on BEV point cloud.

Usage:
    python scripts/visualize_gt_bev.py --dataroot /home/harshit/nuScenes_data --sample-idx 0
    python scripts/visualize_gt_bev.py --dataroot /home/harshit/nuScenes_data --num-samples 5
"""
import matplotlib
matplotlib.use("Agg")

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from nuscenes_centerpoint.data.box_utils import boxes_to_corners_2d
from nuscenes_centerpoint.data.class_mapping import CLASSES
from nuscenes_centerpoint.data.nuscenes_dataset import NuScenesPointPillarsDataset

# Per-class colors
CLASS_COLORS: dict[str, str] = {
    "car": "#00FF00",         # green
    "pedestrian": "#FF0000",  # red
    "barrier": "#0088FF",     # blue
    "truck": "#FF8800",       # orange
}

# Subsample limit for plotting speed
MAX_PLOT_PTS: int = 50_000

# BEV spatial range (meters)
X_RANGE: tuple[float, float] = (-50.0, 50.0)
Y_RANGE: tuple[float, float] = (-50.0, 50.0)


def plot_bev_with_gt(
    points: np.ndarray,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    title: str = "",
    save_path: str | None = None,
) -> None:
    """Plot BEV point cloud with oriented GT boxes and heading arrows.

    Args:
        points: (N, 4) float32 -- x, y, z, intensity in lidar frame.
        gt_boxes: (M, 7) float32 -- [x, y, z, dx, dy, dz, yaw].
        gt_labels: (M,) int64 -- class indices.
        title: Plot title string.
        save_path: If given, save figure here instead of showing.
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))

    # Subsample points for plotting speed
    if len(points) > MAX_PLOT_PTS:
        idx = np.random.choice(len(points), MAX_PLOT_PTS, replace=False)
        plot_pts = points[idx]
    else:
        plot_pts = points

    # Point cloud colored by height (z)
    ax.scatter(
        plot_pts[:, 0], plot_pts[:, 1],
        c=plot_pts[:, 2],
        cmap="viridis",
        s=0.3,
        alpha=0.5,
    )

    # Oriented GT boxes
    if len(gt_boxes) > 0:
        corners = boxes_to_corners_2d(gt_boxes)  # (M, 4, 2)

        for i in range(len(gt_boxes)):
            cls_name = CLASSES[gt_labels[i]]
            color = CLASS_COLORS.get(cls_name, "#FFFFFF")

            # Box polygon
            polygon = plt.Polygon(
                corners[i], fill=False,
                edgecolor=color, linewidth=1.5,
            )
            ax.add_patch(polygon)

            # Heading arrow (center -> front midpoint, 40% of box length)
            cx, cy = gt_boxes[i, 0], gt_boxes[i, 1]
            yaw = gt_boxes[i, 6]
            arrow_len = gt_boxes[i, 3] * 0.4
            ax.annotate(
                "",
                xy=(cx + arrow_len * np.cos(yaw), cy + arrow_len * np.sin(yaw)),
                xytext=(cx, cy),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.5),
            )

    # Legend with per-class counts
    legend_handles = []
    for cls_idx, cls_name in enumerate(CLASSES):
        color = CLASS_COLORS.get(cls_name, "#FFFFFF")
        count = int(np.sum(gt_labels == cls_idx)) if len(gt_labels) > 0 else 0
        handle = plt.Line2D(
            [0], [0], color=color, linewidth=2, label=f"{cls_name} ({count})",
        )
        legend_handles.append(handle)
    ax.legend(handles=legend_handles, loc="upper right", fontsize=10)

    ax.set_xlim(X_RANGE)
    ax.set_ylim(Y_RANGE)
    ax.set_aspect("equal")
    ax.set_xlabel("X (m) -- forward")
    ax.set_ylabel("Y (m) -- left")
    ax.set_title(title or "BEV -- GT Boxes on LiDAR Point Cloud")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize GT boxes on BEV point cloud")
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
        "--save-dir", type=str, default="outputs/gt_viz",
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

        title = (
            f"Sample {idx} | {meta['scene_name']} | "
            f"token: {meta['sample_token'][:8]}... | "
            f"{meta['num_gt_boxes']} GT boxes | {len(points)} points"
        )
        save_path = os.path.join(args.save_dir, f"gt_bev_{idx:04d}.png")

        print(f"\nSample {idx}:")
        print(f"  Points: {points.shape}")
        print(f"  GT boxes: {gt_boxes.shape}")
        for cls_idx, cls_name in enumerate(CLASSES):
            count = int(np.sum(gt_labels == cls_idx))
            if count > 0:
                print(f"  {cls_name}: {count}")

        plot_bev_with_gt(points, gt_boxes, gt_labels, title=title, save_path=save_path)

    print(f"\nDone. Saved {len(indices)} plots to {args.save_dir}/")


if __name__ == "__main__":
    main()
