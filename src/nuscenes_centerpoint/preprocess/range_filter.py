"""Range filtering for LiDAR point clouds."""
import numpy as np


def filter_points_range(points: np.ndarray, point_range: list[float]) -> np.ndarray:
    """Filter points to a spatial bounding box.

    Args:
        points: (N, C) array where first 3 columns are x, y, z. C >= 3.
        point_range: [x_min, y_min, z_min, x_max, y_max, z_max].

    Returns:
        (M, C) filtered points within the range.
    """
    if len(points) == 0:
        return points

    x_min, y_min, z_min, x_max, y_max, z_max = point_range
    mask = (
        (points[:, 0] >= x_min) & (points[:, 0] <= x_max)
        & (points[:, 1] >= y_min) & (points[:, 1] <= y_max)
        & (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
    )
    return points[mask]
