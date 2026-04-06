"""NMS utilities for CenterPoint.

- rotated_bev_iou: Shapely-based rotated IoU (used by eval/metrics.py)
- center_distance_nms: center-distance suppression (Phase 7 — placeholder for now)
"""
from __future__ import annotations
import math

import torch
from shapely.geometry import Polygon


def box7_to_polygon(box: torch.Tensor) -> Polygon:
    """Convert [x, y, z, dx, dy, dz, yaw] to Shapely BEV polygon."""
    x = box[0].item()
    y = box[1].item()
    dx = box[3].item()
    dy = box[4].item()
    yaw = box[6].item()
    hw, hh = dx / 2.0, dy / 2.0
    corners_local = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    corners_world = [
        (x + cx * cos_y - cy * sin_y, y + cx * sin_y + cy * cos_y)
        for cx, cy in corners_local
    ]
    return Polygon(corners_world)


def rotated_bev_iou(box_a: torch.Tensor, box_b: torch.Tensor) -> float:
    """Compute rotated BEV IoU between two 7D boxes [x,y,z,dx,dy,dz,yaw]."""
    assert box_a.shape == (7,), f"Expected (7,) box, got {box_a.shape}"
    assert box_b.shape == (7,), f"Expected (7,) box, got {box_b.shape}"
    poly_a = box7_to_polygon(box_a)
    poly_b = box7_to_polygon(box_b)
    if not poly_a.is_valid or not poly_b.is_valid:
        return 0.0
    inter = poly_a.intersection(poly_b).area
    union = poly_a.union(poly_b).area
    if union < 1e-8:
        return 0.0
    return inter / union


def center_distance_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    class_ids: torch.Tensor,
    dist_thresholds: dict[int, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Center-distance NMS — placeholder (returns inputs unchanged).

    Real implementation in Phase 7: per-class, sort by score desc,
    suppress if 2D center distance < threshold.
    """
    return boxes, scores, class_ids
