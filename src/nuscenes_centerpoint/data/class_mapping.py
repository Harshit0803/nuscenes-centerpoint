"""nuScenes category to reduced class mapping."""
from typing import Optional


# Our detection classes
CLASSES = ["car", "pedestrian", "barrier", "truck"]
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}

# nuScenes category prefix/name -> our class name
_CATEGORY_MAP = {
    # Car
    "vehicle.car": "car",
    # Pedestrian (all subcategories)
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "human.pedestrian.personal_mobility": "pedestrian",
    "human.pedestrian.stroller": "pedestrian",
    "human.pedestrian.wheelchair": "pedestrian",
    # Barrier
    "movable_object.barrier": "barrier",
    # Truck
    "vehicle.truck": "truck",
}


def map_nuscenes_category(category_name: str) -> Optional[str]:
    """Map a nuScenes category name to our reduced class set.

    Args:
        category_name: Full nuScenes category string,
            e.g. "vehicle.car", "human.pedestrian.adult"

    Returns:
        One of "car", "pedestrian", "barrier", or None if not in our class set.
    """
    return _CATEGORY_MAP.get(category_name)


def category_to_idx(category_name: str) -> Optional[int]:
    """Map a nuScenes category name directly to class index.

    Returns:
        Integer class index (0=car, 1=pedestrian, 2=barrier), or None.
    """
    cls = map_nuscenes_category(category_name)
    if cls is None:
        return None
    return CLASS_TO_IDX[cls]
