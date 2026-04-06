"""Pillar scatter -- place sparse pillar features onto a dense BEV pseudo-image.

This is the bridge between sparse pillar representation and dense 2D convolution.
Each pillar's learned feature vector is placed at its grid coordinates on a
(B, C, H, W) canvas, producing the "pseudo-image" that the 2D CNN backbone consumes.

Axis convention (explicit):
    PyTorch 2D conv expects (B, C, H, W).
    We define: H = ny (y-axis bins), W = nx (x-axis bins).
    Scatter indexes as: canvas[b, :, y_idx, x_idx] = pillar_vector
    pillar_coords from Phase 2: [:, 0] = x_idx, [:, 1] = y_idx

    This matches the reference implementation convention (B, C, y, x).
    Note: Phase 2 occupancy visualization uses grid[x_idx, y_idx] (transposed).
    When visualizing pseudo-image channels, use imshow(channel.T) or adjust
    extent/axes to match Phase 2 orientation.
"""
import torch
import torch.nn as nn


class PillarScatter(nn.Module):
    """Scatter sparse pillar features into a dense BEV pseudo-image."""

    def __init__(self, in_channels: int, nx: int, ny: int) -> None:
        """
        Args:
            in_channels: Feature dimension per pillar (e.g. 64).
            nx: Number of grid cells along x-axis (e.g. 400).
            ny: Number of grid cells along y-axis (e.g. 400).
        """
        super().__init__()
        self.in_channels = in_channels
        self.nx = nx
        self.ny = ny

    def forward(
        self,
        pillar_vectors: torch.Tensor,
        pillar_coords: torch.Tensor,
        num_pillars: torch.Tensor,
    ) -> torch.Tensor:
        """Scatter pillar features to BEV grid.

        Args:
            pillar_vectors: (B, P, C) -- one feature vector per pillar.
            pillar_coords: (B, P, 2) int -- grid coordinates [x_idx, y_idx].
            num_pillars: (B,) int -- number of real pillars per sample.
                Only the first num_pillars[b] entries are scattered;
                the rest are zero-padding and MUST NOT be scattered
                (they all have coords [0,0] and would overwrite real data).

        Returns:
            (B, C, ny, nx) -- dense pseudo-image.
        """
        B = pillar_vectors.shape[0]
        device = pillar_vectors.device

        canvas = torch.zeros(
            (B, self.in_channels, self.ny, self.nx),
            dtype=pillar_vectors.dtype,
            device=device,
        )

        for b in range(B):
            n = num_pillars[b].item()
            if n == 0:
                continue
            # Unpack grid coords for real pillars only
            x_idx = pillar_coords[b, :n, 0].long()  # (n,)
            y_idx = pillar_coords[b, :n, 1].long()  # (n,)
            feats = pillar_vectors[b, :n, :]         # (n, C)

            # Scatter: canvas[b, :, y_idx, x_idx] = feats
            # H dimension = y_idx, W dimension = x_idx
            canvas[b, :, y_idx, x_idx] = feats.T     # (C, n) into (C, ny, nx)

        return canvas
