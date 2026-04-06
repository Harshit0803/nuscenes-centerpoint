"""Loss functions for CenterPoint training.

Three components:
1. Gaussian Focal Loss — heatmap supervision (understands Gaussian blob structure)
2. Masked L1 Loss — regression at GT center pixels only (offset, wlh, yaw)
3. compute_centerpoint_loss — weighted sum with per-component logging

Key difference from PointPillars focal loss: no anchor matching, no one-hot encoding.
Positive locations are GT center pixels (target == 1.0), falloff pixels (0 < target < 1.0)
get down-weighted by (1 - target)^beta so near-center FPs are penalized less.
"""

import torch


def gaussian_focal_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 2.0,
    beta: float = 4.0,
) -> torch.Tensor:
    """Gaussian focal loss for heatmap training.

    At positive locations (target == 1.0):
        L = -(1 - p)^alpha * log(p)

    At falloff/background locations (target < 1.0):
        L = -(1 - target)^beta * p^alpha * log(1 - p)

    The (1 - target)^beta factor down-weights pixels near GT centers where the
    Gaussian falloff is high — a prediction near a GT center is less egregious
    than a prediction in empty space.

    Args:
        pred: (B, C, H, W) sigmoid probabilities from CenterHead heatmap branch.
        target: (B, C, H, W) Gaussian heatmap targets from assign_heatmap_targets.
        alpha: Focusing exponent at positive locations (default 2.0).
        beta: Down-weighting exponent for falloff pixels (default 4.0).

    Returns:
        Scalar loss, normalized by number of positive pixels.
    """
    # Clamp predictions to avoid log(0) = NaN
    pred = pred.clamp(min=1e-4, max=1 - 1e-4)

    # Positive locations: target == 1.0 (GT centers)
    pos_mask = target.eq(1.0).float()
    # Negative locations: target < 1.0 (falloff + background)
    neg_mask = target.lt(1.0).float()

    # Positive loss: -(1-p)^alpha * log(p) at GT centers
    pos_loss = -((1 - pred) ** alpha) * torch.log(pred) * pos_mask

    # Negative loss: -(1-target)^beta * p^alpha * log(1-p) at falloff + background
    neg_loss = (
        -((1 - target) ** beta) * (pred ** alpha) * torch.log(1 - pred) * neg_mask
    )

    num_pos = pos_mask.sum().clamp(min=1.0)
    loss = (pos_loss.sum() + neg_loss.sum()) / num_pos
    return loss


def masked_l1_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """L1 loss at GT center pixels only, zero elsewhere.

    The mask gates the loss so regression is only supervised where GT objects
    exist. Without this, the model would train on noise at all 200x200 empty
    pixels — silent failure where loss looks fine but predictions are garbage.

    Args:
        pred: (B, C, H, W) model prediction (offset, wlh, or yaw).
        target: (B, C, H, W) regression target.
        mask: (B, H, W) binary mask, 1.0 at GT centers.

    Returns:
        Scalar loss, normalized by number of positive pixels.
    """
    # Expand mask to broadcast over channels: (B, 1, H, W)
    mask_expanded = mask.unsqueeze(1)
    loss = torch.abs(pred - target) * mask_expanded
    num_pos = mask.sum().clamp(min=1.0)
    return loss.sum() / num_pos


def compute_centerpoint_loss(
    pred: dict[str, torch.Tensor],
    target: dict[str, torch.Tensor],
    loss_config: dict,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute total CenterPoint loss.

    Combines Gaussian focal loss on heatmap with masked L1 on regression heads.
    Each component is independently normalized by number of positive pixels,
    then combined with configurable weights.

    Args:
        pred: Model output dict with keys:
            heatmap: (B, C, H, W) sigmoid probabilities
            offset: (B, 2, H, W) sub-pixel center correction
            wlh: (B, 3, H, W) width, length, height
            yaw: (B, 2, H, W) sin(yaw), cos(yaw)
        target: Batch target dict with keys:
            heatmap: (B, C, H, W) Gaussian heatmap targets
            offset: (B, 2, H, W) sub-pixel offset targets
            wlh_target: (B, 3, H, W) size targets
            yaw_target: (B, 2, H, W) sin/cos yaw targets
            reg_mask: (B, H, W) binary mask at GT center pixels
        loss_config: Dict with weights and focal params:
            heatmap_weight (default 1.0)
            offset_weight (default 1.0)
            wlh_weight (default 0.2)
            yaw_weight (default 1.0)
            focal_alpha (default 2.0)
            focal_beta (default 4.0)

    Returns:
        total_loss: Scalar tensor (differentiable).
        loss_dict: Dict of individual losses as floats (for TensorBoard logging).
    """
    hm_weight = loss_config.get("heatmap_weight", 1.0)
    off_weight = loss_config.get("offset_weight", 1.0)
    wlh_weight = loss_config.get("wlh_weight", 0.2)
    yaw_weight = loss_config.get("yaw_weight", 1.0)
    focal_alpha = loss_config.get("focal_alpha", 2.0)
    focal_beta = loss_config.get("focal_beta", 4.0)

    hm_loss = gaussian_focal_loss(
        pred["heatmap"], target["heatmap"], alpha=focal_alpha, beta=focal_beta
    )
    off_loss = masked_l1_loss(pred["offset"], target["offset"], target["reg_mask"])
    wlh_loss = masked_l1_loss(pred["wlh"], target["wlh_target"], target["reg_mask"])
    yaw_loss = masked_l1_loss(pred["yaw"], target["yaw_target"], target["reg_mask"])

    total = (
        hm_weight * hm_loss
        + off_weight * off_loss
        + wlh_weight * wlh_loss
        + yaw_weight * yaw_loss
    )

    loss_dict = {
        "heatmap_loss": hm_loss.item(),
        "offset_loss": off_loss.item(),
        "wlh_loss": wlh_loss.item(),
        "yaw_loss": yaw_loss.item(),
        "total_loss": total.item(),
    }
    return total, loss_dict
