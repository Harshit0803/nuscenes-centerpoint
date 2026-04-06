"""CenterHead: 4 parallel regression branches for anchor-free detection.

Architecture -- 4 independent branches sharing (B, in_channels, H, W) input:
    heatmap: Conv2d -> BN -> ReLU -> Conv2d -> sigmoid  -> (B, num_classes, H, W)
    offset:  Conv2d -> BN -> ReLU -> Conv2d             -> (B, 2, H, W)
    wlh:     Conv2d -> BN -> ReLU -> Conv2d             -> (B, 3, H, W)
    yaw:     Conv2d -> BN -> ReLU -> Conv2d             -> (B, 2, H, W)

Critical: heatmap final conv bias = -2.19 so sigmoid(-2.19) ~ 0.1.
Without this, initial heatmap ~0.5 everywhere -> focal loss explodes.
"""
import math

import torch
import torch.nn as nn


class CenterHead(nn.Module):
    """Four parallel lightweight heads for center-based detection."""

    def __init__(
        self,
        in_channels: int = 384,
        shared_channels: int = 64,
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes

        # Heatmap branch -- sigmoid output, bias init to -2.19
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(in_channels, shared_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(shared_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(shared_channels, num_classes, 1),
        )

        # Offset branch -- sub-pixel center correction
        self.offset_head = nn.Sequential(
            nn.Conv2d(in_channels, shared_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(shared_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(shared_channels, 2, 1),
        )

        # WLH branch -- box dimensions in meters
        self.wlh_head = nn.Sequential(
            nn.Conv2d(in_channels, shared_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(shared_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(shared_channels, 3, 1),
        )

        # Yaw branch -- sin(yaw), cos(yaw)
        self.yaw_head = nn.Sequential(
            nn.Conv2d(in_channels, shared_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(shared_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(shared_channels, 2, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming init for all convs. Heatmap final bias = -2.19."""
        for head in [self.heatmap_head, self.offset_head, self.wlh_head, self.yaw_head]:
            for m in head.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

        # Critical: heatmap bias init so sigmoid output starts at ~0.1
        # -log((1 - 0.1) / 0.1) = -log(9) = -2.197
        hm_final_conv = self.heatmap_head[-1]
        nn.init.constant_(hm_final_conv.bias, -math.log((1 - 0.1) / 0.1))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            x: (B, in_channels, H, W) -- neck output feature map.

        Returns dict:
            heatmap: (B, num_classes, H, W) -- sigmoid probabilities
            offset:  (B, 2, H, W) -- sub-pixel center correction
            wlh:     (B, 3, H, W) -- box dimensions in meters
            yaw:     (B, 2, H, W) -- (sin(yaw), cos(yaw))
        """
        return {
            "heatmap": torch.sigmoid(self.heatmap_head(x)),
            "offset": self.offset_head(x),
            "wlh": self.wlh_head(x),
            "yaw": self.yaw_head(x),
        }
