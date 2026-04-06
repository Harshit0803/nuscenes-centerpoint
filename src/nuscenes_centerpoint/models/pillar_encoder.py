"""Pillar Feature Network (PFN) -- the first trainable module in PointPillars.

Converts per-pillar point sets into a single learned feature vector per pillar.

Forward order:
    (B, P, T, 9) -> mask padding -> Conv1d(9,64) -> BN -> ReLU -> re-mask -> max-pool -> (B, P, 64)

Masking note:
    Padded points are zeros from Phase 2. Conv1d(bias=False) maps zeros to zeros.
    However, BatchNorm normalizes across all positions including padding, so its
    affine transform can produce nonzero values at padded positions. We re-mask
    after BN/ReLU so padded positions cannot win the max-pool. The BN running
    statistics are slightly contaminated by padding -- this is an acceptable
    approximation used by most PointPillars implementations.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PillarFeatureNet(nn.Module):
    """Shared MLP (via Conv1d) + max-pool over points in each pillar.

    This is a simplified PointNet: one linear layer shared across all points,
    followed by symmetric aggregation (max-pool).
    """

    def __init__(self, in_channels: int = 9, out_channels: int = 64) -> None:
        super().__init__()
        self.out_channels = out_channels
        # Conv1d with kernel_size=1 is equivalent to a shared Linear(in, out)
        # applied independently to each point. bias=False so zero inputs -> zero outputs.
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01)

    def forward(
        self,
        pillar_features: torch.Tensor,
        num_points_per_pillar: torch.Tensor,
    ) -> torch.Tensor:
        """Encode each pillar's point set into a single feature vector.

        Args:
            pillar_features: (B, P, T, C) -- P pillars, T max points, C features.
                First num_points_per_pillar[b, p] points are real, rest are zero-padding.
            num_points_per_pillar: (B, P) int -- actual point count per pillar.

        Returns:
            (B, P, out_channels) -- one feature vector per pillar.
        """
        B, P, T, C = pillar_features.shape
        device = pillar_features.device

        # -- Build mask: True for real points, False for padding --
        # point_ids: (T,) = [0, 1, ..., T-1]
        # npp_flat: (B*P,)
        point_ids = torch.arange(T, device=device)
        npp_flat = num_points_per_pillar.reshape(-1)
        # mask: (B*P, T) -- True where point_id < actual count
        mask = point_ids[None, :] < npp_flat[:, None]
        # (B*P, 1, T) for broadcasting with (B*P, out_channels, T)
        mask_float = mask.unsqueeze(1).float()

        # -- Reshape for Conv1d: (B, P, T, C) -> (B*P, C, T) --
        x = pillar_features.reshape(B * P, T, C)
        x = x.permute(0, 2, 1).contiguous()  # (B*P, C, T)

        # -- Forward: Conv1d -> BN -> ReLU -> re-mask -> max-pool --
        x = self.conv(x)                  # (B*P, out_channels, T)
        x = self.bn(x)                    # (B*P, out_channels, T)
        x = F.relu(x)                     # (B*P, out_channels, T)

        # Re-mask: zero out padded positions so they cannot win the max-pool.
        # After BN, padded positions may be nonzero due to affine transform.
        x = x * mask_float                # (B*P, out_channels, T)

        # Max-pool over points dimension -> one vector per pillar
        x = torch.max(x, dim=-1).values  # (B*P, out_channels)

        # Reshape back to (B, P, out_channels)
        x = x.reshape(B, P, self.out_channels)
        return x
