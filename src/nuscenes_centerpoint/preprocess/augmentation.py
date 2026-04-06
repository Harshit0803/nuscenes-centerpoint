"""Data augmentation for PointPillars training.

Three levels of augmentation to break memorization:
  A. Global scene transforms — rotation, scaling, translation of entire scene
  B. GT sampling — paste objects from other frames (handled in gt_database.py)
  C. Object-level jitter — small per-object rotation + translation

Pipeline order in apply_augmentation():
  object jitter → GT sampling → global rotation → global scale → global translate

Why this order:
  - Object jitter before GT sampling: pasted objects are already varied, don't jitter them
  - GT sampling before global transforms: pasted objects get same rotation/scale as native
  - Range filter happens AFTER augmentation in the dataset (not here)
"""
import numpy as np


def points_in_box(points: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Test which points fall inside a single oriented 3D box.

    Translates points to box center, rotates into box-local frame (undo yaw),
    then checks axis-aligned half-extents.

    Args:
        points: (N, 4) [x, y, z, intensity] or (N, 3+).
        box: (7,) [x, y, z, dx, dy, dz, yaw].

    Returns:
        (N,) bool mask — True for points inside the box.
    """
    # Translate to box center
    shifted = points[:, :3] - box[:3]

    # Rotate into box-local frame by -yaw
    cos_a = np.cos(-box[6])
    sin_a = np.sin(-box[6])
    local_x = shifted[:, 0] * cos_a - shifted[:, 1] * sin_a
    local_y = shifted[:, 0] * sin_a + shifted[:, 1] * cos_a
    local_z = shifted[:, 2]

    # Check half-extents
    hdx = box[3] / 2.0
    hdy = box[4] / 2.0
    hdz = box[5] / 2.0

    return (
        (np.abs(local_x) <= hdx)
        & (np.abs(local_y) <= hdy)
        & (np.abs(local_z) <= hdz)
    )


def global_rotation(
    points: np.ndarray,
    gt_boxes: np.ndarray,
    rotation_range: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate entire scene (points + boxes) around Z-axis by random angle.

    Args:
        points: (N, 4) [x, y, z, intensity].
        gt_boxes: (M, 7) [x, y, z, dx, dy, dz, yaw].
        rotation_range: (min_rad, max_rad) uniform sample range.

    Returns:
        Rotated (points, gt_boxes). Intensity unchanged.
    """
    if len(gt_boxes) == 0:
        angle = np.random.uniform(*rotation_range)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot_points = points.copy()
        rot_points[:, 0] = points[:, 0] * cos_a - points[:, 1] * sin_a
        rot_points[:, 1] = points[:, 0] * sin_a + points[:, 1] * cos_a
        return rot_points, gt_boxes

    angle = np.random.uniform(*rotation_range)
    cos_a, sin_a = np.cos(angle), np.sin(angle)

    # Rotate point XY
    rot_points = points.copy()
    rot_points[:, 0] = points[:, 0] * cos_a - points[:, 1] * sin_a
    rot_points[:, 1] = points[:, 0] * sin_a + points[:, 1] * cos_a

    # Rotate box centers + update yaw
    rot_boxes = gt_boxes.copy()
    rot_boxes[:, 0] = gt_boxes[:, 0] * cos_a - gt_boxes[:, 1] * sin_a
    rot_boxes[:, 1] = gt_boxes[:, 0] * sin_a + gt_boxes[:, 1] * cos_a
    rot_boxes[:, 6] += angle

    return rot_points, rot_boxes


def global_scaling(
    points: np.ndarray,
    gt_boxes: np.ndarray,
    scaling_range: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Scale entire scene by random factor.

    Scales xyz positions and box sizes. Intensity and yaw unchanged.

    Args:
        points: (N, 4) [x, y, z, intensity].
        gt_boxes: (M, 7) [x, y, z, dx, dy, dz, yaw].
        scaling_range: (min_factor, max_factor) uniform sample range.

    Returns:
        Scaled (points, gt_boxes).
    """
    factor = np.random.uniform(*scaling_range)

    scaled_points = points.copy()
    scaled_points[:, :3] *= factor  # scale xyz, keep intensity

    scaled_boxes = gt_boxes.copy()
    if len(gt_boxes) > 0:
        scaled_boxes[:, :6] *= factor  # scale center xyz + sizes dxdydz
        # yaw unchanged by isotropic scaling

    return scaled_points, scaled_boxes


def global_translation(
    points: np.ndarray,
    gt_boxes: np.ndarray,
    translation_std: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Jitter entire scene by random offset sampled from N(0, std).

    Z translation kept small (0.05m std) to prevent hovering/ground-clipping.

    Args:
        points: (N, 4) [x, y, z, intensity].
        gt_boxes: (M, 7) [x, y, z, dx, dy, dz, yaw].
        translation_std: [std_x, std_y, std_z] in meters.

    Returns:
        Translated (points, gt_boxes).
    """
    offset = np.random.normal(0, translation_std, size=3).astype(np.float32)

    trans_points = points.copy()
    trans_points[:, :3] += offset

    trans_boxes = gt_boxes.copy()
    if len(gt_boxes) > 0:
        trans_boxes[:, :3] += offset

    return trans_points, trans_boxes


def object_jitter(
    points: np.ndarray,
    gt_boxes: np.ndarray,
    rotation_range: tuple[float, float],
    translation_std: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Independently jitter each GT box and its interior points.

    For each box:
    1. Find points inside the box
    2. Apply small random rotation around box center (Z-axis)
    3. Apply small random XY translation
    4. Move both the box and its interior points

    Args:
        points: (N, 4) [x, y, z, intensity].
        gt_boxes: (M, 7) [x, y, z, dx, dy, dz, yaw].
        rotation_range: (min_rad, max_rad) per-object rotation range.
        translation_std: [std_x, std_y, std_z] per-object translation.

    Returns:
        Jittered (points, gt_boxes).
    """
    if len(gt_boxes) == 0:
        return points.copy(), gt_boxes.copy()

    jittered_points = points.copy()
    jittered_boxes = gt_boxes.copy()

    for i in range(len(gt_boxes)):
        mask = points_in_box(points, gt_boxes[i])
        if mask.sum() == 0:
            continue

        # Random rotation around box center (Z-axis only)
        angle = np.random.uniform(*rotation_range)
        cos_a, sin_a = np.cos(angle), np.sin(angle)

        # Random translation
        offset = np.random.normal(0, translation_std, size=3).astype(np.float32)

        # Rotate interior points around box center
        cx, cy = gt_boxes[i, 0], gt_boxes[i, 1]
        rel_x = jittered_points[mask, 0] - cx
        rel_y = jittered_points[mask, 1] - cy
        jittered_points[mask, 0] = rel_x * cos_a - rel_y * sin_a + cx + offset[0]
        jittered_points[mask, 1] = rel_x * sin_a + rel_y * cos_a + cy + offset[1]
        jittered_points[mask, 2] += offset[2]

        # Update box center + yaw
        jittered_boxes[i, 0] += offset[0]
        jittered_boxes[i, 1] += offset[1]
        jittered_boxes[i, 2] += offset[2]
        jittered_boxes[i, 6] += angle

    return jittered_points, jittered_boxes


def apply_augmentation(
    points: np.ndarray,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    config: dict,
    gt_database: object | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full augmentation pipeline. Order matters.

    Pipeline: object jitter → GT sampling → global rotation → global scale → global translate.

    Args:
        points: (N, 4) [x, y, z, intensity].
        gt_boxes: (M, 7) [x, y, z, dx, dy, dz, yaw].
        gt_labels: (M,) int class indices.
        config: Dict with 'augmentation' key containing all aug params.
        gt_database: Optional GTDatabase instance for GT sampling.

    Returns:
        Augmented (points, gt_boxes, gt_labels).
    """
    aug = config["augmentation"]

    # C. Object-level jitter (before GT sampling — pasted objects shouldn't be jittered)
    points, gt_boxes = object_jitter(
        points,
        gt_boxes,
        rotation_range=tuple(aug["object_rotation_range"]),
        translation_std=aug["object_translation_std"],
    )

    # B. GT sampling (before global transforms — pasted objects get same rotation)
    if gt_database is not None:
        from nuscenes_centerpoint.preprocess.gt_database import sample_and_paste

        points, gt_boxes, gt_labels = sample_and_paste(
            points,
            gt_boxes,
            gt_labels,
            gt_database=gt_database,
            sampling_config=aug["gt_sampling"],
        )

    # A. Global transforms (applied to unified scene: native + pasted)
    points, gt_boxes = global_rotation(
        points, gt_boxes, tuple(aug["global_rotation_range"]),
    )
    points, gt_boxes = global_scaling(
        points, gt_boxes, tuple(aug["global_scaling_range"]),
    )
    points, gt_boxes = global_translation(
        points, gt_boxes, aug["global_translation_std"],
    )

    return points, gt_boxes, gt_labels
