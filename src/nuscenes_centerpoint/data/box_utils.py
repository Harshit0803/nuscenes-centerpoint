"""Box format conversions for nuScenes -> internal representation.

Internal box format: [x, y, z, dx, dy, dz, yaw]
    (x, y, z)     = center in ego frame
    (dx, dy, dz)  = size (length, width, height)
    yaw           = heading around z-axis (radians)
"""
import numpy as np
from pyquaternion import Quaternion
from typing import Optional


def quat_to_yaw(q: list[float]) -> float:
    """Extract yaw (rotation about z-axis) from quaternion.

    Args:
        q: Quaternion as [w, x, y, z].

    Returns:
        Yaw angle in radians.
    """
    quat = Quaternion(q)
    # yaw = rotation about z-axis
    # Extract from rotation matrix: atan2(R[1,0], R[0,0])
    R = quat.rotation_matrix
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return float(yaw)


def ann_to_box_global(ann: dict) -> np.ndarray:
    """Convert a single nuScenes annotation dict to box in global frame.

    Args:
        ann: Dict with keys 'translation' [x,y,z], 'size' [w,l,h],
             'rotation' [w,x,y,z].

    Returns:
        Box as (7,) array: [x, y, z, dx, dy, dz, yaw] in global frame.
    """
    x, y, z = ann["translation"]
    # nuScenes size order: [width, length, height]
    w, l, h = ann["size"]
    yaw = quat_to_yaw(ann["rotation"])
    # Our convention: dx=length, dy=width, dz=height
    # (dx along heading direction, dy perpendicular)
    return np.array([x, y, z, l, w, h, yaw], dtype=np.float32)


def transform_box_to_ego(
    box_global: np.ndarray,
    T_global_from_ego: np.ndarray,
) -> np.ndarray:
    """Transform a box from global frame to ego frame.

    Args:
        box_global: (7,) array [x, y, z, dx, dy, dz, yaw] in global frame.
        T_global_from_ego: (4, 4) transformation matrix.

    Returns:
        (7,) array [x, y, z, dx, dy, dz, yaw] in ego frame.
    """
    # Invert: T_ego_from_global = inv(T_global_from_ego)
    T_ego_from_global = np.linalg.inv(T_global_from_ego)

    # Transform center position
    center_global = np.array([box_global[0], box_global[1], box_global[2], 1.0])
    center_ego = T_ego_from_global @ center_global

    # Extract ego yaw from transform to rotate heading
    R_ego_from_global = T_ego_from_global[:3, :3]
    ego_yaw = np.arctan2(R_ego_from_global[1, 0], R_ego_from_global[0, 0])

    # Rotate box heading
    yaw_ego = box_global[6] - ego_yaw

    # Size is frame-invariant
    return np.array([
        center_ego[0], center_ego[1], center_ego[2],
        box_global[3], box_global[4], box_global[5],
        yaw_ego,
    ], dtype=np.float32)


def transform_box_to_lidar(
    box_global: np.ndarray,
    T_global_from_lidar: np.ndarray,
) -> np.ndarray:
    """Transform a box from global frame to lidar frame.

    Args:
        box_global: (7,) array in global frame.
        T_global_from_lidar: (4, 4) transformation from lidar to global.

    Returns:
        (7,) array in lidar frame.
    """
    T_lidar_from_global = np.linalg.inv(T_global_from_lidar)

    # Transform center
    center_global = np.array([
        box_global[0], box_global[1], box_global[2], 1.0
    ])
    center_lidar = T_lidar_from_global @ center_global

    # Rotate heading
    R = T_lidar_from_global[:3, :3]
    rotation_yaw = np.arctan2(R[1, 0], R[0, 0])
    yaw_lidar = box_global[6] - rotation_yaw

    return np.array([
        center_lidar[0], center_lidar[1], center_lidar[2],
        box_global[3], box_global[4], box_global[5],
        yaw_lidar,
    ], dtype=np.float32)


def boxes_to_corners_2d(boxes: np.ndarray) -> np.ndarray:
    """Convert boxes to 2D BEV corner points for visualization.

    Args:
        boxes: (N, 7) array [x, y, z, dx, dy, dz, yaw].

    Returns:
        (N, 4, 2) array of BEV corner coordinates.
    """
    N = boxes.shape[0]
    x, y = boxes[:, 0], boxes[:, 1]
    dx, dy = boxes[:, 3], boxes[:, 4]
    yaw = boxes[:, 6]

    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)

    # Half extents
    hdx = dx / 2.0
    hdy = dy / 2.0

    # Corner offsets in local frame (before rotation)
    # Order: front-left, front-right, rear-right, rear-left
    corners_x = np.array([hdx, hdx, -hdx, -hdx])   # (4, N)
    corners_y = np.array([hdy, -hdy, -hdy, hdy])

    # Rotate corners
    rot_x = cos_yaw[None, :] * corners_x - sin_yaw[None, :] * corners_y
    rot_y = sin_yaw[None, :] * corners_x + cos_yaw[None, :] * corners_y

    # Translate to box center
    corners = np.zeros((N, 4, 2), dtype=np.float32)
    corners[:, :, 0] = (rot_x + x[None, :]).T
    corners[:, :, 1] = (rot_y + y[None, :]).T

    return corners
