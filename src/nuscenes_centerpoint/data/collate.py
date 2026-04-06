"""Custom collate function for variable-length point clouds and pillar tensors.

Why a custom collate?
---------------------
PyTorch's default_collate calls torch.stack, which requires all tensors in the
batch to have the same shape. Two things break this assumption:

1. Raw point clouds: each scan has a different number of points (N varies).
2. GT boxes: each frame has a different number of objects (M varies).

These MUST stay as lists — there is no fixed size to pad to (and padding
would be wasteful / misleading).

However, after pillarization, the pillar tensors ARE fixed-size because we
pad every sample to (max_pillars, max_points_per_pillar, 9). So those CAN
be stacked into a regular batch tensor via torch.stack.

This collate handles both modes:
- Phase 1 (no pillars): everything stays as lists
- Phase 2+ (with pillars): pillar tensors are stacked, GT stays as lists
"""
import torch
from typing import Any


def pointpillars_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate a batch of dataset samples.

    Args:
        batch: List of dicts from NuScenesPointPillarsDataset.__getitem__

    Returns:
        Dict with:
            points: list[Tensor] — each (N_i, 4), variable length
            gt_boxes: list[Tensor] — each (M_i, 7), variable length
            gt_labels: list[Tensor] — each (M_i,), variable length
            metadata: list[dict]

        If pillarized, also includes:
            pillar_features: Tensor (B, max_pillars, max_pts, 9) — STACKED
            pillar_coords: Tensor (B, max_pillars, 2) — STACKED
            num_points_per_pillar: Tensor (B, max_pillars) — STACKED
            num_pillars: Tensor (B,) — STACKED

        If heatmap targets present (CenterPoint), also includes:
            heatmap: Tensor (B, num_classes, 200, 200) — STACKED
            offset: Tensor (B, 2, 200, 200) — STACKED
            wlh_target: Tensor (B, 3, 200, 200) — STACKED
            yaw_target: Tensor (B, 2, 200, 200) — STACKED
            reg_mask: Tensor (B, 200, 200) — STACKED
    """
    collated = {
        "points": [sample["points"] for sample in batch],
        "gt_boxes": [sample["gt_boxes"] for sample in batch],
        "gt_labels": [sample["gt_labels"] for sample in batch],
        "metadata": [sample["metadata"] for sample in batch],
    }

    # Pillar tensors are fixed-size (padded to max_pillars) — safe to stack
    if "pillar_features" in batch[0]:
        collated["pillar_features"] = torch.stack(
            [s["pillar_features"] for s in batch]
        )
        collated["pillar_coords"] = torch.stack(
            [s["pillar_coords"] for s in batch]
        )
        collated["num_points_per_pillar"] = torch.stack(
            [s["num_points_per_pillar"] for s in batch]
        )
        collated["num_pillars"] = torch.tensor(
            [s["num_pillars"] for s in batch], dtype=torch.int32
        )

    # Heatmap targets are fixed-size (200x200) — safe to stack
    if "heatmap" in batch[0]:
        collated["heatmap"] = torch.stack([s["heatmap"] for s in batch])
        collated["offset"] = torch.stack([s["offset"] for s in batch])
        collated["wlh_target"] = torch.stack([s["wlh_target"] for s in batch])
        collated["yaw_target"] = torch.stack([s["yaw_target"] for s in batch])
        collated["reg_mask"] = torch.stack([s["reg_mask"] for s in batch])

    return collated
