"""NMS utilities for CenterPoint.

- rotated_bev_iou: Shapely-based rotated IoU (used by eval/metrics.py)
- center_distance_nms: per-class center-distance suppression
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
    """Per-class center-distance NMS.

    For each class: sort by score descending, suppress if 2D center
    distance to a higher-scoring kept detection < threshold.

    Args:
        boxes: (N, 7) -- [x, y, z, dx, dy, dz, yaw]
        scores: (N,)
        class_ids: (N,) long
        dist_thresholds: {class_id: distance_in_meters}. Defaults:
            car=2.0m, ped=0.5m, barrier=1.0m, truck=3.0m

    Returns:
        (kept_boxes, kept_scores, kept_class_ids)
    """
    if dist_thresholds is None:
        dist_thresholds = {0: 2.0, 1: 0.5, 2: 1.0, 3: 3.0}

    if boxes.shape[0] == 0:
        return boxes, scores, class_ids

    keep_indices: list[torch.Tensor] = []

    for cls in class_ids.unique():
        cls_val = cls.item()
        cls_mask = class_ids == cls
        cls_boxes = boxes[cls_mask]
        cls_scores = scores[cls_mask]
        cls_original_indices = cls_mask.nonzero(as_tuple=True)[0]

        thresh = dist_thresholds.get(cls_val, 2.0)

        # Sort by score descending
        order = cls_scores.argsort(descending=True)
        cls_boxes = cls_boxes[order]
        cls_original_indices = cls_original_indices[order]

        # Greedy suppression by center distance
        centers = cls_boxes[:, :2]  # (K, 2) -- x, y
        suppressed = torch.zeros(len(cls_boxes), dtype=torch.bool, device=boxes.device)

        for i in range(len(cls_boxes)):
            if suppressed[i]:
                continue
            # Suppress all lower-scoring boxes within threshold distance
            dists = torch.norm(centers[i + 1:] - centers[i], dim=-1)
            suppress_mask = dists < thresh
            suppressed[i + 1:] |= suppress_mask

        keep_indices.append(cls_original_indices[~suppressed])

    if not keep_indices:
        return boxes[:0], scores[:0], class_ids[:0]

    keep = torch.cat(keep_indices)
    return boxes[keep], scores[keep], class_ids[keep]
