"""2D CNN backbone for BEV pseudo-image feature extraction.

Three downsampling blocks, each with a strided conv followed by N stacked
Conv+BN+ReLU layers (no skip connections -- these are NOT residual blocks).
Returns multi-scale feature maps for the neck/FPN.

Input:  (B, 64, 400, 400)  -- pseudo-image from scatter
Output: [(B, 64, 200, 200), (B, 128, 100, 100), (B, 256, 50, 50)]
"""
import torch.nn as nn


class Backbone2D(nn.Module):
    """Multi-scale 2D convolutional backbone."""

    def __init__(
        self,
        in_channels: int,
        out_channels: list[int],
        layer_nums: list[int],
        layer_strides: list[int],
    ) -> None:
        """
        Args:
            in_channels: Input channels (64 from PFN).
            out_channels: Output channels per block, e.g. [64, 128, 256].
            layer_nums: Number of stacked conv layers per block, e.g. [3, 5, 5].
            layer_strides: Downsampling stride for first conv in each block, e.g. [2, 2, 2].
        """
        super().__init__()
        assert len(out_channels) == len(layer_nums) == len(layer_strides)

        self.blocks = nn.ModuleList()
        ch_in = in_channels

        for i in range(len(layer_strides)):
            layers = []
            # First conv: downsample with stride
            layers.append(nn.Conv2d(ch_in, out_channels[i], 3,
                                    stride=layer_strides[i], padding=1, bias=False))
            layers.append(nn.BatchNorm2d(out_channels[i], eps=1e-3, momentum=0.01))
            layers.append(nn.ReLU(inplace=True))

            # Stacked conv layers (same channels, stride=1, no skip connections)
            for _ in range(layer_nums[i]):
                layers.append(nn.Conv2d(out_channels[i], out_channels[i], 3,
                                        padding=1, bias=False))
                layers.append(nn.BatchNorm2d(out_channels[i], eps=1e-3, momentum=0.01))
                layers.append(nn.ReLU(inplace=True))

            ch_in = out_channels[i]
            self.blocks.append(nn.Sequential(*layers))

        # Kaiming init for all conv weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: "torch.Tensor") -> list["torch.Tensor"]:
        """
        Args:
            x: (B, C, H, W) pseudo-image.

        Returns:
            List of feature maps at each scale, e.g.:
            [(B, 64, 200, 200), (B, 128, 100, 100), (B, 256, 50, 50)]
        """
        outs = []
        for block in self.blocks:
            x = block(x)
            outs.append(x)
        return outs
