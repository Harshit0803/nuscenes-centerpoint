"""BEV IoU utilities for anchor-GT matching.

We approximate rotated boxes with axis-aligned BEV boxes to simplify IoU
computation during target assignment. The nearest_bev function swaps dx/dy
when |yaw| > pi/4 so the axis-aligned box tightly bounds the rotated one.

This approximation is fast and sufficient for anchor matching. Final
evaluation should use proper rotated IoU.
"""
import copy
import numpy as np
import torch


def limit_period(val: torch.Tensor, offset: float = 0.5, period: float = np.pi) -> torch.Tensor:
    """Normalize angle to [-offset*period, (1-offset)*period].

    Default: offset=0.5, period=pi -> range [-pi/2, pi/2].
    """
    return val - torch.floor(val / period + offset) * period


def nearest_bev(boxes: torch.Tensor) -> torch.Tensor:
    """Convert 7D boxes to axis-aligned 2D BEV boxes.

    For each box, if |yaw| > pi/4 (after normalization), swap dx and dy
    so the axis-aligned box tightly bounds the rotated one.

    Args:
        boxes: (N, 7) [x, y, z, dx, dy, dz, yaw].

    Returns:
        (N, 4) [x1, y1, x2, y2] axis-aligned BEV boxes.
    """
    # Extract xy center and size
    bev = boxes[:, [0, 1, 3, 4]].clone()  # (N, 4): x, y, dx, dy

    # Normalize yaw to [-pi/2, pi/2]
    yaw_norm = limit_period(boxes[:, 6], offset=0.5, period=np.pi)

    # Swap dx/dy when |yaw| > pi/4 (box is more rotated than not)
    swap_mask = torch.abs(yaw_norm) > (np.pi / 4)
    bev[swap_mask] = bev[swap_mask][:, [0, 1, 3, 2]]  # swap dx <-> dy

    # Convert center+size to corner format
    xy = bev[:, :2]
    wh = bev[:, 2:]
    x1y1 = xy - wh / 2
    x2y2 = xy + wh / 2
    return torch.cat([x1y1, x2y2], dim=-1)  # (N, 4)


def iou2d(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Axis-aligned 2D IoU between two sets of boxes.

    Args:
        boxes1: (N, 4) [x1, y1, x2, y2].
        boxes2: (M, 4) [x1, y1, x2, y2].

    Returns:
        (N, M) IoU matrix.
    """
    # Intersection corners
    x1 = torch.maximum(boxes1[:, 0][:, None], boxes2[:, 0][None, :])
    y1 = torch.maximum(boxes1[:, 1][:, None], boxes2[:, 1][None, :])
    x2 = torch.minimum(boxes1[:, 2][:, None], boxes2[:, 2][None, :])
    y2 = torch.minimum(boxes1[:, 3][:, None], boxes2[:, 3][None, :])

    inter_w = torch.clamp(x2 - x1, min=0)
    inter_h = torch.clamp(y2 - y1, min=0)
    inter_area = inter_w * inter_h

    # Areas
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    union = area1[:, None] + area2[None, :] - inter_area + 1e-8
    return inter_area / union


def bev_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """BEV IoU between two sets of 7D boxes using axis-aligned approximation.

    Args:
        boxes1: (N, 7) [x, y, z, dx, dy, dz, yaw].
        boxes2: (M, 7) [x, y, z, dx, dy, dz, yaw].

    Returns:
        (N, M) IoU matrix.
    """
    return iou2d(nearest_bev(boxes1), nearest_bev(boxes2))
