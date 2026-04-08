"""Gaussian heatmap target generator for CenterPoint.

For each GT box:
  1. Project center (cx, cy) from lidar frame → heatmap pixel space
  2. Compute Gaussian radius from box BEV footprint (CornerNet formula)
  3. Render Gaussian blob on per-class heatmap at (cx_int, cy_int)
  4. At integer center pixel: store sub-pixel offset, wlh, sin/cos yaw, reg mask

Coordinate convention (matches scatter.py):
    Heatmap layout: (num_classes, H, W) = (num_classes, ny, nx)
    H dimension = y-axis (rows), W dimension = x-axis (columns)
    heatmap[cls, cy_int, cx_int]

Critical invariants:
    - Heatmap is (200, 200), NOT (400, 400). All coords divided by voxel_size AND stride.
    - Gaussian radius computed in heatmap pixel space: dx / HM_CELL_SIZE.
    - Offset is sub-pixel only: cx_hm_float - floor(cx_hm_float) in [0, 1).
    - Yaw encoded as (sin(yaw), cos(yaw)) -- no +/-pi discontinuity.
"""
import math

import numpy as np

from nuscenes_centerpoint.data.class_mapping import NUM_CLASSES

# --- Locked pillar grid config (must match training config) ---
X_MIN: float = -50.0
X_MAX: float =  50.0
Y_MIN: float = -50.0
Y_MAX: float =  50.0
VOXEL_SIZE: float = 0.25    # meters per pillar cell (x and y)
STRIDE: int = 2             # backbone downsampling factor

# Heatmap cell size: each heatmap pixel covers this many meters
HM_CELL_SIZE: float = VOXEL_SIZE * STRIDE  # 0.5 m/pixel

# Heatmap spatial dimensions
HM_W: int = int(round((X_MAX - X_MIN) / HM_CELL_SIZE))  # 200 (x-axis, columns)
HM_H: int = int(round((Y_MAX - Y_MIN) / HM_CELL_SIZE))  # 200 (y-axis, rows)


# ---------------------------------------------------------------------------
# Gaussian utilities
# ---------------------------------------------------------------------------

def gaussian_radius(det_size: tuple[float, float], min_overlap: float = 0.7) -> int:
    """Minimum Gaussian radius such that a predicted peak at min_overlap IoU still matches GT.

    Solves three geometric cases from CornerNet (Law & Deng 2018):
      Case 1: GT box fully inside predicted circle
      Case 2: Predicted circle fully inside GT box
      Case 3: Partial overlap

    Returns the minimum radius across all three cases (most restrictive constraint).

    Args:
        det_size: (height, width) of the object in heatmap pixel space.
                  height = dy / HM_CELL_SIZE, width = dx / HM_CELL_SIZE.
        min_overlap: Target IoU threshold (default 0.7).

    Returns:
        Integer radius in heatmap pixels (minimum 0).
    """
    height, width = det_size

    a1 = 1.0
    b1 = float(height + width)
    c1 = width * height * (1.0 - min_overlap) / (1.0 + min_overlap)
    sq1 = math.sqrt(max(b1 ** 2 - 4.0 * a1 * c1, 0.0))
    r1 = (b1 + sq1) / 2.0

    a2 = 4.0
    b2 = 2.0 * (height + width)
    c2 = (1.0 - min_overlap) * width * height
    sq2 = math.sqrt(max(b2 ** 2 - 4.0 * a2 * c2, 0.0))
    r2 = (b2 + sq2) / 2.0

    a3 = 4.0 * min_overlap
    b3 = -2.0 * min_overlap * (height + width)
    c3 = (min_overlap - 1.0) * width * height
    sq3 = math.sqrt(max(b3 ** 2 - 4.0 * a3 * c3, 0.0))
    r3 = (b3 + sq3) / 2.0

    return max(0, int(min(r1, r2, r3)))


def _gaussian_2d(shape: tuple[int, int], sigma: float) -> np.ndarray:
    """2D isotropic Gaussian kernel, centered, shape (H, W)."""
    m, n = [(s - 1) / 2.0 for s in shape]
    y, x = np.ogrid[-m : m + 1, -n : n + 1]
    h = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma)).astype(np.float32)
    h[h < np.finfo(h.dtype).eps * h.max()] = 0.0
    return h


def draw_gaussian(
    heatmap: np.ndarray,
    cx_int: int,
    cy_int: int,
    radius: int,
) -> None:
    """Render a Gaussian blob onto heatmap in-place (element-wise maximum).

    Using max instead of add: overlapping blobs don't accumulate -- peak stays at 1.0.

    Args:
        heatmap: (H, W) float32 -- modified in-place.
        cx_int: Integer x-coordinate (column, W dimension).
        cy_int: Integer y-coordinate (row, H dimension).
        radius: Gaussian radius in pixels.
    """
    diameter = 2 * radius + 1
    sigma = diameter / 6.0
    gaussian = _gaussian_2d((diameter, diameter), sigma=sigma)

    H, W = heatmap.shape

    left   = min(cx_int, radius)
    right  = min(W - cx_int, radius + 1)
    top    = min(cy_int, radius)
    bottom = min(H - cy_int, radius + 1)

    hm_crop  = heatmap[cy_int - top  : cy_int + bottom, cx_int - left : cx_int + right]
    gau_crop = gaussian[radius - top : radius + bottom,  radius - left : radius + right]

    if hm_crop.size > 0 and gau_crop.size > 0:
        np.maximum(hm_crop, gau_crop, out=hm_crop)


# ---------------------------------------------------------------------------
# Main target assigner
# ---------------------------------------------------------------------------

def assign_heatmap_targets(
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    num_classes: int = NUM_CLASSES,
    min_overlap: float = 0.7,
) -> dict[str, np.ndarray]:
    """Generate Gaussian heatmap targets for one training sample.

    Args:
        gt_boxes:   (M, 7) float32 -- [x, y, z, dx, dy, dz, yaw] in lidar frame.
        gt_labels:  (M,)   int64   -- class indices (0=car, 1=ped, 2=barrier, 3=truck).
        num_classes: Number of detection classes.
        min_overlap: IoU overlap for Gaussian radius (default 0.7).

    Returns dict:
        heatmap:  (num_classes, HM_H, HM_W) float32  -- Gaussian blobs, values in [0, 1]
        offset:   (2, HM_H, HM_W)           float32  -- sub-pixel (x, y) offsets in [0, 1)
        wlh:      (3, HM_H, HM_W)           float32  -- log(dx), log(dy), log(dz) at GT centers
        yaw:      (2, HM_H, HM_W)           float32  -- (sin(yaw), cos(yaw)) at GT centers
        reg_mask: (HM_H, HM_W)              float32  -- 1.0 at GT center pixels, 0 elsewhere
    """
    heatmap  = np.zeros((num_classes, HM_H, HM_W), dtype=np.float32)
    offset   = np.zeros((2, HM_H, HM_W),           dtype=np.float32)
    wlh      = np.zeros((3, HM_H, HM_W),           dtype=np.float32)
    yaw_map  = np.zeros((2, HM_H, HM_W),           dtype=np.float32)
    reg_mask = np.zeros((HM_H, HM_W),              dtype=np.float32)

    for i in range(len(gt_boxes)):
        box     = gt_boxes[i]
        cls_idx = int(gt_labels[i])
        cx_m    = float(box[0])
        cy_m    = float(box[1])
        dx      = float(box[3])
        dy      = float(box[4])
        dz      = float(box[5])
        angle   = float(box[6])

        # Project center to heatmap pixel space
        # cx_hm: x-axis float index (column), cy_hm: y-axis float index (row)
        cx_hm = (cx_m - X_MIN) / HM_CELL_SIZE   # in [0, HM_W)
        cy_hm = (cy_m - Y_MIN) / HM_CELL_SIZE   # in [0, HM_H)

        cx_int = int(cx_hm)
        cy_int = int(cy_hm)

        if not (0 <= cx_int < HM_W and 0 <= cy_int < HM_H):
            continue

        # Gaussian radius in heatmap pixel space
        w_hm   = dx / HM_CELL_SIZE
        h_hm   = dy / HM_CELL_SIZE
        radius = gaussian_radius((h_hm, w_hm), min_overlap=min_overlap)
        radius = max(1, radius)

        draw_gaussian(heatmap[cls_idx], cx_int=cx_int, cy_int=cy_int, radius=radius)

        # Sub-pixel offset -- must be in [0, 1)
        offset[0, cy_int, cx_int] = cx_hm - cx_int
        offset[1, cy_int, cx_int] = cy_hm - cy_int

        # Box dimensions in log-space: log(meters)
        # L1 in log-space ≈ relative error (Taylor: log(1+δ)≈δ), so a 0.5m error
        # on a 0.7m ped and a 0.5m error on a 6m truck are penalized proportionally.
        # Removes the need for wlh_weight=0.2 to prevent truck dims dominating ped dims.
        wlh[0, cy_int, cx_int] = math.log(max(dx, 1e-3))
        wlh[1, cy_int, cx_int] = math.log(max(dy, 1e-3))
        wlh[2, cy_int, cx_int] = math.log(max(dz, 1e-3))

        # Yaw: sin/cos encoding, recovered at inference with atan2(sin_pred, cos_pred)
        yaw_map[0, cy_int, cx_int] = math.sin(angle)
        yaw_map[1, cy_int, cx_int] = math.cos(angle)

        # Regression mask
        reg_mask[cy_int, cx_int] = 1.0

    return {
        "heatmap":  heatmap,
        "offset":   offset,
        "wlh":      wlh,
        "yaw":      yaw_map,
        "reg_mask": reg_mask,
    }
