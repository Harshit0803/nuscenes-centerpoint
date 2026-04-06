from __future__ import annotations
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from nuscenes_pointpillars.inference.nms import rotated_bev_iou

DEFAULT_CLASSES = ["car", "pedestrian", "barrier", "truck"]


def _to_numpy(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x


def _box_corners_bev(box: np.ndarray) -> np.ndarray:
    """4 BEV corners of a 7D box [x,y,z,dx,dy,dz,yaw]. Returns (4, 2)."""
    x, y, dx, dy, yaw = box[0], box[1], box[3], box[4], box[6]
    hw, hh = dx / 2.0, dy / 2.0
    corners_local = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    return corners_local @ R.T + np.array([x, y])


def _draw_box(
    ax: plt.Axes,
    box: np.ndarray,
    color: str,
    linestyle: str = "-",
    alpha: float = 1.0,
) -> None:
    corners = _box_corners_bev(box)
    poly = plt.Polygon(
        corners, fill=False, edgecolor=color, linewidth=1.5,
        linestyle=linestyle, alpha=alpha,
    )
    ax.add_patch(poly)
    # Heading arrow: center -> midpoint of front face
    front = (corners[1] + corners[2]) / 2.0
    ax.annotate(
        "", xy=(front[0], front[1]), xytext=(box[0], box[1]),
        arrowprops=dict(arrowstyle="->", color=color, lw=1.2, alpha=alpha),
    )


def plot_bev_predictions(
    points: torch.Tensor | np.ndarray,       # (N, 4) lidar x,y,z,intensity
    gt_boxes: torch.Tensor | np.ndarray,     # (M, 7)
    pred_boxes: torch.Tensor | np.ndarray,   # (K, 7)
    pred_scores: torch.Tensor | np.ndarray,  # (K,)
    pred_class_ids: torch.Tensor | np.ndarray,  # (K,) long
    gt_class_ids: torch.Tensor | np.ndarray,    # (M,) long
    class_names: list[str] = DEFAULT_CLASSES,
    iou_thresh: float = 0.5,
    score_thresh: float = 0.05,
    x_range: tuple[float, float] = (-50.0, 50.0),
    y_range: tuple[float, float] = (-50.0, 50.0),
    save_path: str | None = None,
) -> None:
    """Render BEV with TP=green, FP=red, FN=yellow, GT matched=gray dashed.

    Predictions below score_thresh are hidden (display-only threshold, not eval).
    """
    pts = _to_numpy(points)
    gt_b = _to_numpy(gt_boxes)
    pb = _to_numpy(pred_boxes)
    ps = _to_numpy(pred_scores)
    pc = _to_numpy(pred_class_ids).astype(int)
    gc = _to_numpy(gt_class_ids).astype(int)

    # Filter by display score threshold
    disp_mask = ps >= score_thresh
    pb = pb[disp_mask]
    ps = ps[disp_mask]
    pc = pc[disp_mask]

    # Match predictions to GT -> TP / FP labels
    order = np.argsort(-ps)
    pred_tp = np.zeros(len(pb), dtype=bool)
    matched_gt: set[int] = set()

    for idx in order:
        best_iou = 0.0
        best_j = -1
        for j in range(len(gt_b)):
            if j in matched_gt or gc[j] != pc[idx]:
                continue
            iou = rotated_bev_iou(
                torch.tensor(pb[idx], dtype=torch.float32),
                torch.tensor(gt_b[j], dtype=torch.float32),
            )
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= iou_thresh and best_j >= 0:
            pred_tp[idx] = True
            matched_gt.add(best_j)

    gt_fn = np.array([j not in matched_gt for j in range(len(gt_b))])

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(12, 12), facecolor="#111111")
    ax.set_facecolor("#111111")

    # Point cloud (BEV scatter, xy)
    ax.scatter(pts[:, 0], pts[:, 1], s=0.2, c="#aaaaaa", alpha=0.3, rasterized=True)

    # GT boxes
    for j, gb in enumerate(gt_b):
        color = "yellow" if gt_fn[j] else "#555555"
        _draw_box(ax, gb, color=color, linestyle="--", alpha=0.85)

    # Predicted boxes
    for i, (b, score, cls) in enumerate(zip(pb, ps, pc)):
        color = "lime" if pred_tp[i] else "red"
        _draw_box(ax, b, color=color, linestyle="-", alpha=0.9)
        ax.text(b[0], b[1] + 0.5, f"{score:.2f}", fontsize=5, color=color, ha="center", va="bottom")

    # Per-class count overlay
    lines = []
    for ci, cn in enumerate(class_names):
        gt_c = int((gc == ci).sum())
        tp_c = int(pred_tp[pc == ci].sum()) if (pc == ci).any() else 0
        fp_c = int((~pred_tp[pc == ci]).sum()) if (pc == ci).any() else 0
        fn_c = int(((gc == ci) & gt_fn).sum())
        lines.append(f"{cn:<12} {tp_c}TP  {fp_c}FP  {fn_c}FN  ({gt_c} GT)")

    count_str = "\n".join(lines)
    ax.text(
        0.02, 0.98, count_str, transform=ax.transAxes, fontsize=7,
        verticalalignment="top", color="white", family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#222222", alpha=0.85),
    )

    # Legend patches
    legend_patches = [
        mpatches.Patch(color="lime", label="TP"),
        mpatches.Patch(color="red", label="FP"),
        mpatches.Patch(color="yellow", label="FN (GT unmatched)"),
        mpatches.Patch(color="#555555", label="GT matched"),
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=8,
              facecolor="#222222", edgecolor="white", labelcolor="white")

    ax.set_xlim(x_range)
    ax.set_ylim(y_range)
    ax.set_xlabel("x (m)", color="white")
    ax.set_ylabel("y (m)", color="white")
    ax.tick_params(colors="white")
    ax.set_title(f"BEV Predictions (score>={score_thresh})", color="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("white")

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#111111")
        plt.close(fig)
    else:
        plt.show()
