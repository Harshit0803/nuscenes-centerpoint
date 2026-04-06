"""GT sampling database for data augmentation.

The "secret sauce" for training on small datasets. Builds a database of
per-object point clouds from the training set, then pastes random objects
into each training frame during augmentation.

Points are stored in BOX-LOCAL frame (center=0,0,0, yaw=0) so they can be
pasted at any location without slope/tilt artifacts. This is the industry
standard used by SECOND, CenterPoint, and OpenPCDet.

During paste:
  1. Sample random objects from the database
  2. Transform points from box-local back to scene coordinates
  3. Check for collisions with existing GT boxes
  4. Add non-colliding objects to the scene
"""
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nuscenes_centerpoint.data.class_mapping import CLASSES
from nuscenes_centerpoint.preprocess.augmentation import points_in_box


@dataclass
class GTSample:
    """One ground truth object extracted from the training set.

    Attributes:
        box: (7,) [x, y, z, dx, dy, dz, yaw] — original location in scene.
        label: Class index (0=car, 1=ped, 2=barrier, 3=truck).
        points_local: (K, 4) points in box-local frame [x, y, z, intensity].
            Center at (0,0,0), yaw=0. Intensity preserved from original.
        num_interior_points: Number of LiDAR points inside the box.
    """
    box: np.ndarray
    label: int
    points_local: np.ndarray
    num_interior_points: int


class GTDatabase:
    """Load and sample from a pre-built GT object database."""

    def __init__(self, db_path: str | Path) -> None:
        """Load pickle database.

        Args:
            db_path: Path to gt_database.pkl built by build_gt_database.py.
        """
        db_path = Path(db_path)
        if not db_path.exists():
            raise FileNotFoundError(f"GT database not found: {db_path}")

        with open(db_path, "rb") as f:
            self.db: dict[int, list[GTSample]] = pickle.load(f)

        # Print stats on load
        for cls_idx, samples in sorted(self.db.items()):
            cls_name = CLASSES[cls_idx] if cls_idx < len(CLASSES) else f"class_{cls_idx}"
            pts_counts = [s.num_interior_points for s in samples]
            print(
                f"  GT DB: {cls_name:12s} — {len(samples):5d} objects, "
                f"pts/obj: median={np.median(pts_counts):.0f}, "
                f"mean={np.mean(pts_counts):.1f}, "
                f"range=[{min(pts_counts)}, {max(pts_counts)}]"
            )

    def sample_class(self, class_idx: int, count: int) -> list[GTSample]:
        """Sample random objects of a given class (without replacement).

        Args:
            class_idx: Class index to sample from.
            count: Maximum number of objects to sample.

        Returns:
            List of GTSample objects (may be fewer than count if DB is small).
        """
        available = self.db.get(class_idx, [])
        if len(available) == 0:
            return []
        n = min(count, len(available))
        indices = np.random.choice(len(available), size=n, replace=False)
        return [available[i] for i in indices]


def _transform_local_to_scene(
    points_local: np.ndarray,
    box: np.ndarray,
) -> np.ndarray:
    """Transform points from box-local frame back to scene coordinates.

    Args:
        points_local: (K, 4) [x, y, z, intensity] in box-local frame.
        box: (7,) [x, y, z, dx, dy, dz, yaw] target location.

    Returns:
        (K, 4) points in scene coordinates.
    """
    cos_a = np.cos(box[6])
    sin_a = np.sin(box[6])

    scene_pts = points_local.copy()
    # Rotate from local (yaw=0) to scene yaw
    scene_pts[:, 0] = points_local[:, 0] * cos_a - points_local[:, 1] * sin_a + box[0]
    scene_pts[:, 1] = points_local[:, 0] * sin_a + points_local[:, 1] * cos_a + box[1]
    scene_pts[:, 2] = points_local[:, 2] + box[2]
    # intensity (col 3) unchanged

    return scene_pts


def _has_collision_aabb(
    new_box: np.ndarray,
    existing_boxes: np.ndarray,
) -> bool:
    """Check if a box overlaps any existing box using axis-aligned BEV.

    Simple and fast — no torch dependency. Sufficient for collision filtering.

    Args:
        new_box: (7,) [x, y, z, dx, dy, dz, yaw].
        existing_boxes: (N, 7) existing GT boxes.

    Returns:
        True if any overlap detected.
    """
    if len(existing_boxes) == 0:
        return False

    # Convert to AABB: [x1, y1, x2, y2]
    new_x1 = new_box[0] - new_box[3] / 2
    new_y1 = new_box[1] - new_box[4] / 2
    new_x2 = new_box[0] + new_box[3] / 2
    new_y2 = new_box[1] + new_box[4] / 2

    ex_x1 = existing_boxes[:, 0] - existing_boxes[:, 3] / 2
    ex_y1 = existing_boxes[:, 1] - existing_boxes[:, 4] / 2
    ex_x2 = existing_boxes[:, 0] + existing_boxes[:, 3] / 2
    ex_y2 = existing_boxes[:, 1] + existing_boxes[:, 4] / 2

    # Check overlap: NOT (no_overlap)
    overlap_x = (new_x1 < ex_x2) & (new_x2 > ex_x1)
    overlap_y = (new_y1 < ex_y2) & (new_y2 > ex_y1)

    return bool(np.any(overlap_x & overlap_y))


# Minimum points for a DB entry to be usable (prevents single-point "ghosts")
MIN_POINTS_FOR_PASTE = 5


def sample_and_paste(
    points: np.ndarray,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    gt_database: GTDatabase,
    sampling_config: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paste sampled GT objects into the current frame.

    For each class:
    1. Count existing objects of that class
    2. Sample enough from DB to reach the target count
    3. For each sampled object: collision check → transform → paste

    Args:
        points: (N, 4) current scene points.
        gt_boxes: (M, 7) current GT boxes.
        gt_labels: (M,) current GT labels.
        gt_database: Pre-built database of per-object point clouds.
        sampling_config: {class_name: max_total_count} e.g. {"car": 15}.

    Returns:
        Augmented (points, gt_boxes, gt_labels) with pasted objects added.
    """
    new_points_list: list[np.ndarray] = [points]
    new_boxes_list: list[np.ndarray] = []
    new_labels_list: list[np.ndarray] = []

    if len(gt_boxes) > 0:
        new_boxes_list.append(gt_boxes)
        new_labels_list.append(gt_labels)

    # Track all existing boxes for collision checks (grows as we paste)
    all_boxes = gt_boxes.copy() if len(gt_boxes) > 0 else np.zeros((0, 7), dtype=np.float32)

    for cls_name, max_count in sampling_config.items():
        if cls_name not in CLASSES:
            continue
        cls_idx = CLASSES.index(cls_name)

        # How many of this class already exist?
        existing_count = int((gt_labels == cls_idx).sum()) if len(gt_labels) > 0 else 0
        num_to_sample = max(0, max_count - existing_count)
        if num_to_sample == 0:
            continue

        samples = gt_database.sample_class(cls_idx, num_to_sample)

        for sample in samples:
            # Skip entries with too few points (prevents "ghost" detections)
            if sample.num_interior_points < MIN_POINTS_FOR_PASTE:
                continue

            # Collision check against ALL existing + already-pasted boxes
            if _has_collision_aabb(sample.box, all_boxes):
                continue

            # Transform points from box-local frame to scene coordinates
            scene_pts = _transform_local_to_scene(sample.points_local, sample.box)

            new_points_list.append(scene_pts)
            new_boxes_list.append(sample.box[np.newaxis, :])
            new_labels_list.append(np.array([cls_idx], dtype=np.int64))

            # Add to tracking array for future collision checks
            all_boxes = np.vstack([all_boxes, sample.box[np.newaxis, :]])

    result_points = np.concatenate(new_points_list, axis=0)
    result_boxes = (
        np.concatenate(new_boxes_list, axis=0)
        if new_boxes_list
        else np.zeros((0, 7), dtype=np.float32)
    )
    result_labels = (
        np.concatenate(new_labels_list, axis=0)
        if new_labels_list
        else np.array([], dtype=np.int64)
    )

    return result_points, result_boxes, result_labels


def transform_points_to_local(
    points: np.ndarray,
    box: np.ndarray,
) -> np.ndarray:
    """Transform points from scene coordinates to box-local frame.

    Used by build_gt_database.py to store points in canonical orientation.

    Args:
        points: (K, 4) [x, y, z, intensity] in scene coordinates.
        box: (7,) [x, y, z, dx, dy, dz, yaw].

    Returns:
        (K, 4) points in box-local frame (center=0,0,0, yaw=0).
    """
    local_pts = points.copy()

    # Translate to box center
    shifted_x = points[:, 0] - box[0]
    shifted_y = points[:, 1] - box[1]
    shifted_z = points[:, 2] - box[2]

    # Rotate by -yaw to align with axes
    cos_a = np.cos(-box[6])
    sin_a = np.sin(-box[6])
    local_pts[:, 0] = shifted_x * cos_a - shifted_y * sin_a
    local_pts[:, 1] = shifted_x * sin_a + shifted_y * cos_a
    local_pts[:, 2] = shifted_z
    # intensity (col 3) unchanged

    return local_pts
