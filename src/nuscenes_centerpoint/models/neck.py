"""Neck module: upsample multi-scale backbone features and concatenate.

Each backbone scale is independently upsampled to the same spatial resolution
via ConvTranspose2d, then concatenated along the channel dimension.

Input:  [(B, 64, 200, 200), (B, 128, 100, 100), (B, 256, 50, 50)]
Output: (B, 384, 200, 200)   -- 128 * 3 = 384 channels
"""
import torch
import torch.nn as nn


class Neck(nn.Module):
    """Upsample + concatenate multi-scale features."""

    def __init__(
        self,
        in_channels: list[int],
        upsample_strides: list[int],
        out_channels: list[int],
    ) -> None:
        """
        Args:
            in_channels: Input channels per scale, e.g. [64, 128, 256].
            upsample_strides: Upsampling factor per scale, e.g. [1, 2, 4].
                stride=1 keeps spatial size, stride=2 doubles it, stride=4 quadruples.
            out_channels: Output channels per decoder, e.g. [128, 128, 128].
                All scales upsampled to same resolution, then concatenated.
        """
        super().__init__()
        assert len(in_channels) == len(upsample_strides) == len(out_channels)

        self.decoders = nn.ModuleList()
        for i in range(len(in_channels)):
            decoder = nn.Sequential(
                nn.ConvTranspose2d(
                    in_channels[i], out_channels[i],
                    kernel_size=upsample_strides[i],
                    stride=upsample_strides[i],
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels[i], eps=1e-3, momentum=0.01),
                nn.ReLU(inplace=True),
            )
            self.decoders.append(decoder)

        # Kaiming init for ConvTranspose2d
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            xs: List of backbone feature maps at different scales.

        Returns:
            (B, sum(out_channels), H, W) -- concatenated multi-scale features.
        """
        outs = []
        for i, decoder in enumerate(self.decoders):
            outs.append(decoder(xs[i]))
        return torch.cat(outs, dim=1)
