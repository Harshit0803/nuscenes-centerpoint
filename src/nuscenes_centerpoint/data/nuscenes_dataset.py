"""nuScenes dataset for PointPillars training.

Returns LiDAR point cloud in sensor frame and GT boxes for selected classes.
Optionally pillarizes the point cloud into fixed-size tensors.
"""
import numpy as np
import torch
from torch.utils.data import Dataset
from nuscenes.nuscenes import NuScenes
from typing import Optional

from nuscenes_centerpoint.data.class_mapping import map_nuscenes_category, category_to_idx
from nuscenes_centerpoint.data.box_utils import ann_to_box_global, transform_box_to_lidar
from nuscenes_centerpoint.preprocess.range_filter import filter_points_range
from nuscenes_centerpoint.preprocess.pillarize import pillarize
from nuscenes_centerpoint.preprocess.augmentation import apply_augmentation


class NuScenesPointPillarsDataset(Dataset):
    """nuScenes dataset for PointPillars 3D object detection.

    Each sample returns:
        points: (N, 4) float32 -- x, y, z, intensity in lidar frame
        gt_boxes: (M, 7) float32 -- [x,y,z,dx,dy,dz,yaw] in lidar frame
        gt_labels: (M,) int64 -- class indices (0=car, 1=ped, 2=barrier)
        metadata: dict with sample_token, scene_name
    """

    def __init__(
        self,
        dataroot: str,
        version: str = "v1.0-mini",
        split: str = "train",
        point_range: Optional[list[float]] = None,
        min_lidar_pts: int = 1,
        do_pillarize: bool = False,
        pillar_config: Optional[dict] = None,
        augment_config: Optional[dict] = None,
        do_heatmap_targets: bool = False,
    ) -> None:
        """
        Args:
            dataroot: Path to nuScenes data root.
            version: nuScenes version string.
            split: "train" or "val". For v1.0-mini, uses scene-based split.
            point_range: [x_min, y_min, z_min, x_max, y_max, z_max] for filtering.
            min_lidar_pts: Skip annotations with fewer lidar points.
            do_pillarize: If True, pillarize point cloud in __getitem__.
            pillar_config: Dict with pillar params (x_size, y_size, max_points_per_pillar,
                max_pillars). Required when do_pillarize=True.
            augment_config: Dict with augmentation params. None = no augmentation.
                Only used for training split.
            do_heatmap_targets: If True, generate Gaussian heatmap targets for CenterPoint.
        """
        self.dataroot = dataroot
        self.min_lidar_pts = min_lidar_pts
        self.point_range = point_range or [-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]
        self.do_pillarize = do_pillarize
        self.pillar_config = pillar_config
        self.augment_config = augment_config
        self.do_heatmap_targets = do_heatmap_targets
        self.gt_database = None
        if do_pillarize and pillar_config is None:
            raise ValueError("pillar_config is required when do_pillarize=True")

        # Load GT sampling database if augmentation is enabled
        if augment_config is not None:
            gt_db_path = augment_config.get("gt_database_path")
            if gt_db_path:
                from pathlib import Path
                from nuscenes_centerpoint.preprocess.gt_database import GTDatabase
                db_path = Path(gt_db_path)
                if not db_path.is_absolute():
                    # Resolve relative to project root (parent of scripts/)
                    db_path = Path(__file__).parent.parent.parent.parent / db_path
                if db_path.exists():
                    print(f"Loading GT database: {db_path}")
                    self.gt_database = GTDatabase(db_path)
                else:
                    print(f"WARNING: GT database not found: {db_path} — GT sampling disabled")

        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)

        # Split scenes for mini: first 8 train, last 2 val
        all_scenes = self.nusc.scene
        if version == "v1.0-mini":
            if split == "train":
                scene_names = {s["name"] for s in all_scenes[:8]}
            else:
                scene_names = {s["name"] for s in all_scenes[8:]}
        else:
            # For full dataset, use official splits
            from nuscenes.utils.splits import create_splits_scenes
            splits = create_splits_scenes()
            scene_names = set(splits[split])

        # Collect all sample tokens for our split
        self.sample_tokens: list[str] = []
        self.scene_names: dict[str, str] = {}
        for scene in self.nusc.scene:
            if scene["name"] not in scene_names:
                continue
            token = scene["first_sample_token"]
            while token:
                self.sample_tokens.append(token)
                self.scene_names[token] = scene["name"]
                sample = self.nusc.get("sample", token)
                token = sample["next"]

    def __len__(self) -> int:
        return len(self.sample_tokens)

    def __getitem__(self, idx: int) -> dict:
        token = self.sample_tokens[idx]
        sample = self.nusc.get("sample", token)

        # --- Load LiDAR points ---
        lidar_token = sample["data"]["LIDAR_TOP"]
        lidar_data = self.nusc.get("sample_data", lidar_token)
        lidar_path = self.nusc.get_sample_data_path(lidar_token)

        # Raw points: (N, 5) -- x, y, z, intensity, ring
        raw_points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)
        # Keep only x, y, z, intensity
        points = raw_points[:, :4]

        # --- Get lidar sensor transform ---
        cs = self.nusc.get("calibrated_sensor", lidar_data["calibrated_sensor_token"])
        ep = self.nusc.get("ego_pose", lidar_data["ego_pose_token"])

        from nuscenes_frame_io.transforms import quat_trans_to_T
        # quat_trans_to_T signature: (q, t) -- quaternion first, translation second
        T_ego_from_lidar = quat_trans_to_T(cs["rotation"], cs["translation"])
        T_global_from_ego = quat_trans_to_T(ep["rotation"], ep["translation"])
        T_global_from_lidar = T_global_from_ego @ T_ego_from_lidar

        # --- Extract GT boxes ---
        gt_boxes = []
        gt_labels = []

        for ann_token in sample["anns"]:
            ann = self.nusc.get("sample_annotation", ann_token)

            # Filter by class
            cls_idx = category_to_idx(ann["category_name"])
            if cls_idx is None:
                continue

            # Filter by min lidar points
            num_pts = ann.get("num_lidar_pts", 0) or 0
            if num_pts < self.min_lidar_pts:
                continue

            # Convert to our box format in global frame
            box_global = ann_to_box_global({
                "translation": ann["translation"],
                "size": ann["size"],
                "rotation": ann["rotation"],
            })

            # Transform to lidar frame
            box_lidar = transform_box_to_lidar(box_global, T_global_from_lidar)
            gt_boxes.append(box_lidar)
            gt_labels.append(cls_idx)

        if len(gt_boxes) > 0:
            gt_boxes = np.stack(gt_boxes, axis=0)
            gt_labels = np.array(gt_labels, dtype=np.int64)
        else:
            gt_boxes = np.zeros((0, 7), dtype=np.float32)
            gt_labels = np.array([], dtype=np.int64)

        # --- Augmentation (training only, before range filter) ---
        if self.augment_config is not None:
            points, gt_boxes, gt_labels = apply_augmentation(
                points,
                gt_boxes,
                gt_labels,
                config={"augmentation": self.augment_config},
                gt_database=self.gt_database,
            )

        # --- Filter points to range (AFTER augmentation) ---
        points = filter_points_range(points, self.point_range)

        # --- Filter GT boxes whose centers moved outside range ---
        if len(gt_boxes) > 0:
            in_range = (
                (gt_boxes[:, 0] >= self.point_range[0])
                & (gt_boxes[:, 0] <= self.point_range[3])
                & (gt_boxes[:, 1] >= self.point_range[1])
                & (gt_boxes[:, 1] <= self.point_range[4])
            )
            gt_boxes = gt_boxes[in_range]
            gt_labels = gt_labels[in_range]

        # --- Heatmap targets (CenterPoint) — computed on numpy before torch conversion ---
        hm_targets = None
        if self.do_heatmap_targets:
            from nuscenes_centerpoint.preprocess.heatmap_assigner import assign_heatmap_targets
            hm_targets = assign_heatmap_targets(gt_boxes, gt_labels)

        result = {
            "points": torch.from_numpy(points),
            "gt_boxes": torch.from_numpy(gt_boxes),
            "gt_labels": torch.from_numpy(gt_labels),
            "metadata": {
                "sample_token": token,
                "scene_name": self.scene_names[token],
                "num_gt_boxes": len(gt_labels),
            },
        }

        if hm_targets is not None:
            result["heatmap"] = torch.from_numpy(hm_targets["heatmap"])
            result["offset"] = torch.from_numpy(hm_targets["offset"])
            result["wlh_target"] = torch.from_numpy(hm_targets["wlh"])
            result["yaw_target"] = torch.from_numpy(hm_targets["yaw"])
            result["reg_mask"] = torch.from_numpy(hm_targets["reg_mask"])

        # --- Optional pillarization ---
        if self.do_pillarize:
            pc = self.pillar_config
            pillar_data = pillarize(
                points=points,
                x_range=(self.point_range[0], self.point_range[3]),
                y_range=(self.point_range[1], self.point_range[4]),
                z_range=(self.point_range[2], self.point_range[5]),
                pillar_size=(pc["x_size"], pc["y_size"]),
                max_points_per_pillar=pc["max_points_per_pillar"],
                max_pillars=pc["max_pillars"],
            )
            result["pillar_features"] = torch.from_numpy(pillar_data["pillar_features"])
            result["pillar_coords"] = torch.from_numpy(pillar_data["pillar_coords"])
            result["num_points_per_pillar"] = torch.from_numpy(pillar_data["num_points_per_pillar"])
            result["num_pillars"] = pillar_data["num_pillars"]

        return result


# Alias for CenterPoint usage — same dataset, just enable do_heatmap_targets=True
NuScenesCenterPointDataset = NuScenesPointPillarsDataset
