"""Pillarization: convert a point cloud into fixed-size pillar tensors.

Each pillar is a vertical column in the BEV grid. Points are assigned to pillars
by their (x, y) position, then augmented with centroid and pillar-center offsets.

Output features per point: [x, y, z, intensity, x_c, y_c, z_c, x_p, y_p]  (9-dim)
    x_c, y_c, z_c = offset from pillar centroid (mean of points in pillar)
    x_p, y_p      = offset from geometric center of the pillar cell
"""
from collections import defaultdict

import numpy as np


# Feature dimension after augmentation
NUM_POINT_FEATURES = 9


def pillarize(
    points: np.ndarray,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],  # noqa: ARG001 — kept for API symmetry
    pillar_size: tuple[float, float],
    max_points_per_pillar: int,
    max_pillars: int,
) -> dict[str, np.ndarray | int]:
    """Assign points to pillars and compute augmented features.

    Args:
        points: (N, 4) float32 — [x, y, z, intensity], already range-filtered.
        x_range: (x_min, x_max) in meters.
        y_range: (y_min, y_max) in meters.
        z_range: (z_min, z_max) in meters (unused in grid, kept for reference).
        pillar_size: (size_x, size_y) in meters.
        max_points_per_pillar: Max points kept per pillar (excess truncated).
        max_pillars: Max non-empty pillars kept (excess dropped).

    Returns:
        dict with:
            pillar_features: (max_pillars, max_points_per_pillar, 9) float32
            pillar_coords:   (max_pillars, 2) int32 — (x_idx, y_idx) grid coords
            num_points_per_pillar: (max_pillars,) int32 — actual point count per pillar
            num_pillars: int — count of non-empty pillars (rest is zero-padding)
    """
    x_min, x_max = x_range
    y_min, y_max = y_range
    sx, sy = pillar_size
    grid_x = int(round((x_max - x_min) / sx))  # 400
    grid_y = int(round((y_max - y_min) / sy))  # 400

    N = len(points)

    # --- Handle empty point cloud ---
    if N == 0:
        return {
            "pillar_features": np.zeros(
                (max_pillars, max_points_per_pillar, NUM_POINT_FEATURES), dtype=np.float32
            ),
            "pillar_coords": np.zeros((max_pillars, 2), dtype=np.int32),
            "num_points_per_pillar": np.zeros(max_pillars, dtype=np.int32),
            "num_pillars": 0,
        }

    # --- 1. Compute grid indices ---
    x_idx = np.floor((points[:, 0] - x_min) / sx).astype(np.int32)
    y_idx = np.floor((points[:, 1] - y_min) / sy).astype(np.int32)

    # Clamp boundary points (e.g., point at exactly x_max)
    np.clip(x_idx, 0, grid_x - 1, out=x_idx)
    np.clip(y_idx, 0, grid_y - 1, out=y_idx)

    # Flat pillar ID for fast grouping
    flat_id = x_idx * grid_y + y_idx  # unique per grid cell

    # --- 2. Shuffle for random subsampling on truncation ---
    perm = np.random.permutation(N)

    # --- 3. Group points into pillars ---
    # Dict: flat_id -> list of point indices (capped at max_points_per_pillar)
    pillar_dict: dict[int, list[int]] = defaultdict(list)
    for i in perm:
        fid = int(flat_id[i])
        if len(pillar_dict[fid]) < max_points_per_pillar:
            pillar_dict[fid].append(int(i))

    # Cap total pillars (take the first max_pillars encountered)
    pillar_ids = list(pillar_dict.keys())
    num_pillars = min(len(pillar_ids), max_pillars)
    pillar_ids = pillar_ids[:num_pillars]

    # --- 4. Build output tensors ---
    pillar_features = np.zeros(
        (max_pillars, max_points_per_pillar, NUM_POINT_FEATURES), dtype=np.float32
    )
    pillar_coords = np.zeros((max_pillars, 2), dtype=np.int32)
    num_points_per_pillar = np.zeros(max_pillars, dtype=np.int32)

    for p_idx, fid in enumerate(pillar_ids):
        pt_indices = pillar_dict[fid]
        n_pts = len(pt_indices)

        # Grid coordinates
        xi = fid // grid_y
        yi = fid % grid_y
        pillar_coords[p_idx] = [xi, yi]
        num_points_per_pillar[p_idx] = n_pts

        # Extract raw points for this pillar: (n_pts, 4)
        pillar_pts = points[pt_indices]  # [x, y, z, intensity]

        # Centroid offsets: point - mean(points_in_pillar)
        centroid = pillar_pts[:, :3].mean(axis=0)  # (3,)
        x_c = pillar_pts[:, 0] - centroid[0]
        y_c = pillar_pts[:, 1] - centroid[1]
        z_c = pillar_pts[:, 2] - centroid[2]

        # Pillar geometric center in world coordinates
        cx = x_min + (xi + 0.5) * sx
        cy = y_min + (yi + 0.5) * sy
        x_p = pillar_pts[:, 0] - cx
        y_p = pillar_pts[:, 1] - cy

        # Assemble 9-dim features: [x, y, z, intensity, x_c, y_c, z_c, x_p, y_p]
        features = np.column_stack([
            pillar_pts,         # x, y, z, intensity  (4)
            x_c, y_c, z_c,     # centroid offsets     (3)
            x_p, y_p,          # pillar center offsets (2)
        ])  # (n_pts, 9)

        pillar_features[p_idx, :n_pts, :] = features

    return {
        "pillar_features": pillar_features,
        "pillar_coords": pillar_coords,
        "num_points_per_pillar": num_points_per_pillar,
        "num_pillars": num_pillars,
    }


def pillarize_from_config(points: np.ndarray, config: dict) -> dict[str, np.ndarray | int]:
    """Convenience wrapper that reads ranges/sizes from a YAML config dict.

    Args:
        points: (N, 4) float32 point cloud.
        config: Parsed YAML config with 'point_cloud' and 'pillar' sections.

    Returns:
        Same dict as pillarize().
    """
    pc = config["point_cloud"]
    pil = config["pillar"]
    return pillarize(
        points=points,
        x_range=(pc["x_range"][0], pc["x_range"][1]),
        y_range=(pc["y_range"][0], pc["y_range"][1]),
        z_range=(pc["z_range"][0], pc["z_range"][1]),
        pillar_size=(pil["x_size"], pil["y_size"]),
        max_points_per_pillar=pil["max_points_per_pillar"],
        max_pillars=pil["max_pillars"],
    )
