"""Peak extraction decoder for CenterPoint.

Converts heatmap + regression maps -> list of 3D boxes.

Steps:
    1. Local NMS via maxpool2d(3,1,1) -- keeps only local maxima
    2. TopK per class -- cap at K candidates
    3. Score threshold -- filter low-confidence peaks
    4. At each surviving peak: read offset, wlh, yaw -> reconstruct box
    5. yaw = atan2(sin_pred, cos_pred)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from nuscenes_centerpoint.preprocess.heatmap_assigner import X_MIN, Y_MIN, HM_CELL_SIZE


def decode_heatmap(
    output: dict[str, torch.Tensor],
    score_thresh: dict[int, float] | float = 0.1,
    top_k: int = 500,
    log_wlh: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Decode CenterPoint model output to boxes.

    Args:
        output: model output dict with keys: heatmap, offset, wlh, yaw
            heatmap: (B, C, H, W) -- sigmoid probabilities
            offset: (B, 2, H, W) -- sub-pixel correction
            wlh: (B, 3, H, W) -- box dims (raw meters if log_wlh=False, log-meters if True)
            yaw: (B, 2, H, W) -- (sin, cos)
        score_thresh: minimum score to keep. Either a single float applied to all
            classes, or a dict {class_id: threshold} with one entry per class.
            Per-class is needed because raw heatmap activations differ systematically
            across classes -- e.g. far-distance cars peak around 0.05-0.09 while
            pedestrians produce sharper peaks around 0.3-0.5. A single global value
            forces a tradeoff that handicaps at least one class.
        top_k: max candidates per class
        log_wlh: if True, apply exp() to wlh outputs to recover meters from log-space.
            Use for checkpoints trained with log-space wlh targets (full_v5+).
            Use False (default) for checkpoints trained with raw-meter targets (full_v2/v3/v4).

    Returns:
        all_boxes: list of (N_i, 7) tensors per batch -- [x, y, z, dx, dy, dz, yaw]
        all_scores: list of (N_i,) tensors per batch
        all_class_ids: list of (N_i,) tensors per batch (long)
    """
    heatmap = output["heatmap"]  # (B, C, H, W)
    offset = output["offset"]    # (B, 2, H, W)
    wlh = output["wlh"]          # (B, 3, H, W)
    yaw = output["yaw"]          # (B, 2, H, W)

    B, C, H, W = heatmap.shape

    # Step 1: local NMS via maxpool -- zero out non-peak pixels
    hm_max = F.max_pool2d(heatmap, kernel_size=3, stride=1, padding=1)
    keep = (heatmap == hm_max).float()
    heatmap = heatmap * keep

    all_boxes: list[torch.Tensor] = []
    all_scores: list[torch.Tensor] = []
    all_class_ids: list[torch.Tensor] = []

    for b in range(B):
        boxes_b: list[torch.Tensor] = []
        scores_b: list[torch.Tensor] = []
        cls_ids_b: list[torch.Tensor] = []

        for cls in range(C):
            hm_cls = heatmap[b, cls]  # (H, W)

            # Step 2: topK
            hm_flat = hm_cls.view(-1)
            num_candidates = min(top_k, hm_flat.numel())
            topk_scores, topk_inds = hm_flat.topk(num_candidates)

            # Step 3: score threshold (per-class supported)
            if isinstance(score_thresh, dict):
                if cls not in score_thresh:
                    raise KeyError(
                        f"score_thresh dict missing class id {cls}. "
                        f"Provided keys: {sorted(score_thresh.keys())}. "
                        f"Either add this class or pass a single float instead."
                    )
                cls_thresh = score_thresh[cls]
            else:
                cls_thresh = score_thresh
            mask = topk_scores > cls_thresh
            topk_scores = topk_scores[mask]
            topk_inds = topk_inds[mask]

            if topk_scores.numel() == 0:
                continue

            # Convert flat index to (cy, cx)
            # cy = row index (y-axis), cx = column index (x-axis)
            cy = topk_inds // W
            cx = topk_inds % W

            # Step 4: read regression values at peak pixels
            off_x = offset[b, 0, cy, cx]
            off_y = offset[b, 1, cy, cx]
            # wlh: exp() if model was trained with log-space targets (v5+), else raw meters (v2/v3)
            if log_wlh:
                dx = wlh[b, 0, cy, cx].exp()
                dy = wlh[b, 1, cy, cx].exp()
                dz = wlh[b, 2, cy, cx].exp()
            else:
                dx = wlh[b, 0, cy, cx]
                dy = wlh[b, 1, cy, cx]
                dz = wlh[b, 2, cy, cx]
            sin_yaw = yaw[b, 0, cy, cx]
            cos_yaw = yaw[b, 1, cy, cx]

            # Reconstruct center in lidar frame
            # Inverse of: cx_hm = (cx_m - X_MIN) / HM_CELL_SIZE
            cx_m = (cx.float() + off_x) * HM_CELL_SIZE + X_MIN
            cy_m = (cy.float() + off_y) * HM_CELL_SIZE + Y_MIN
            z = torch.zeros_like(cx_m)  # BEV only, z=0

            # Step 5: yaw from sin/cos -- no discontinuity
            yaw_angle = torch.atan2(sin_yaw, cos_yaw)

            # Stack into (N, 7) boxes: [x, y, z, dx, dy, dz, yaw]
            cls_boxes = torch.stack([cx_m, cy_m, z, dx, dy, dz, yaw_angle], dim=-1)
            cls_ids = torch.full(
                (cls_boxes.shape[0],), cls, dtype=torch.long, device=heatmap.device
            )

            boxes_b.append(cls_boxes)
            scores_b.append(topk_scores)
            cls_ids_b.append(cls_ids)

        if boxes_b:
            all_boxes.append(torch.cat(boxes_b, dim=0))
            all_scores.append(torch.cat(scores_b, dim=0))
            all_class_ids.append(torch.cat(cls_ids_b, dim=0))
        else:
            all_boxes.append(torch.zeros(0, 7, device=heatmap.device))
            all_scores.append(torch.zeros(0, device=heatmap.device))
            all_class_ids.append(torch.zeros(0, dtype=torch.long, device=heatmap.device))

    return all_boxes, all_scores, all_class_ids
