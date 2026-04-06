"""CenterPoint end-to-end model.

Pipeline: PillarFeatureNet -> scatter -> Backbone2D -> Neck -> CenterHead

Full tensor flow:
    pillar_features (B, 12000, 32, 9)
        -> PillarFeatureNet -> (B, 12000, 64)
        -> PillarScatter -> (B, 64, 400, 400)
        -> Backbone2D -> [(B,64,200,200), (B,128,100,100), (B,256,50,50)]
        -> Neck -> (B, 384, 200, 200)
        -> CenterHead -> heatmap (B,4,200,200), offset (B,2,200,200),
                          wlh (B,3,200,200), yaw (B,2,200,200)
"""
import torch.nn as nn

from nuscenes_centerpoint.models.pillar_encoder import PillarFeatureNet
from nuscenes_centerpoint.models.scatter import PillarScatter
from nuscenes_centerpoint.models.backbone2d import Backbone2D
from nuscenes_centerpoint.models.neck import Neck
from nuscenes_centerpoint.models.center_head import CenterHead


class CenterPointModel(nn.Module):
    """Complete CenterPoint detector (forward pass only -- no loss or decode)."""

    def __init__(self, config: dict) -> None:
        """
        Args:
            config: Parsed YAML config dict with model, pillar, and point_cloud sections.
        """
        super().__init__()
        pc = config["point_cloud"]
        pil = config["pillar"]
        model = config["model"]

        nx = int(round((pc["x_range"][1] - pc["x_range"][0]) / pil["x_size"]))
        ny = int(round((pc["y_range"][1] - pc["y_range"][0]) / pil["y_size"]))

        # Encoder: per-pillar MLP + max-pool
        self.encoder = PillarFeatureNet(
            in_channels=model["pillar_encoder"]["in_channels"],
            out_channels=model["pillar_encoder"]["out_channels"],
        )

        # Scatter: sparse pillars -> dense pseudo-image
        self.scatter = PillarScatter(
            in_channels=model["pillar_encoder"]["out_channels"],
            nx=nx,
            ny=ny,
        )

        # Backbone: multi-scale 2D conv
        self.backbone = Backbone2D(
            in_channels=model["pillar_encoder"]["out_channels"],
            out_channels=model["backbone"]["out_channels"],
            layer_nums=model["backbone"]["layer_nums"],
            layer_strides=model["backbone"]["layer_strides"],
        )

        # Neck: upsample + concat
        self.neck = Neck(
            in_channels=model["backbone"]["out_channels"],
            upsample_strides=model["neck"]["upsample_strides"],
            out_channels=model["neck"]["out_channels"],
        )

        # Head: heatmap + offset + wlh + yaw
        self.head = CenterHead(
            in_channels=model["center_head"]["in_channels"],
            shared_channels=model["center_head"]["shared_channels"],
            num_classes=model["center_head"]["num_classes"],
        )

    def forward(self, batch: dict) -> dict:
        """Full forward pass from pillarized batch to detection predictions.

        Args:
            batch: Dict from DataLoader with keys:
                pillar_features: (B, P, T, C)
                pillar_coords: (B, P, 2)
                num_points_per_pillar: (B, P)
                num_pillars: (B,)

        Returns:
            Dict with:
                heatmap: (B, num_classes, H, W) -- sigmoid probabilities
                offset:  (B, 2, H, W) -- sub-pixel center correction
                wlh:     (B, 3, H, W) -- box dimensions in meters
                yaw:     (B, 2, H, W) -- (sin(yaw), cos(yaw))
        """
        # Encoder: (B, P, T, C) -> (B, P, 64)
        pillar_vectors = self.encoder(
            batch["pillar_features"],
            batch["num_points_per_pillar"],
        )

        # Scatter: (B, P, 64) -> (B, 64, ny, nx)
        pseudo_image = self.scatter(
            pillar_vectors,
            batch["pillar_coords"],
            batch["num_pillars"],
        )

        # Backbone: (B, 64, H, W) -> list of multi-scale features
        backbone_features = self.backbone(pseudo_image)

        # Neck: list -> (B, 384, H/2, W/2)
        neck_features = self.neck(backbone_features)

        # Head: (B, 384, H/2, W/2) -> heatmap, offset, wlh, yaw
        return self.head(neck_features)
