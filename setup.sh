#!/bin/bash
# CenterPoint Stage 3 — RunPod environment setup
#
# Idempotent: safe to re-run. Designed for /workspace layout where
# pointpillars is already cloned (CenterPoint reuses the GT database
# built by build_gt_database.py in PointPillars).
#
# Usage (from a fresh pod):
#   cd /workspace
#   git clone git@github.com:Harshit0803/nuscenes-centerpoint.git centerpoint
#   bash /workspace/centerpoint/setup.sh

set -e

CP_DIR="/workspace/centerpoint"
PP_DIR="/workspace/pointpillars"
DATAROOT="/workspace/data/nuscenes"
PP_GT="${PP_DIR}/data/gt_database.pkl"
CP_GT="${CP_DIR}/data/gt_database.pkl"

echo "=== CenterPoint setup ==="
echo "  CP_DIR  = ${CP_DIR}"
echo "  PP_DIR  = ${PP_DIR}"
echo "  DATAROOT= ${DATAROOT}"
echo

# ----------------------------------------------------------------------
# 1. System packages
# ----------------------------------------------------------------------
echo "=== Installing system packages ==="
apt-get update -qq && apt-get install -y -qq git nano

# ----------------------------------------------------------------------
# 2. Python dependencies (idempotent — pip skips if already satisfied)
# ----------------------------------------------------------------------
echo "=== Installing Python dependencies ==="
pip install --quiet "numpy>=1.24.0,<2.0.0"
pip install --quiet nuscenes-devkit pyquaternion matplotlib scipy \
    pyyaml opencv-python shapely tensorboard

# ----------------------------------------------------------------------
# 3. Sibling packages (nuscenes_frame_io is required by the dataset)
# ----------------------------------------------------------------------
echo "=== Installing sibling packages ==="
if [ -d "/workspace/nuscenes_frame_io" ]; then
    pip install -e /workspace/nuscenes_frame_io
else
    echo "WARN: /workspace/nuscenes_frame_io not found — run /workspace/setup.sh first"
fi

# ----------------------------------------------------------------------
# 4. Install CenterPoint as editable package
# ----------------------------------------------------------------------
echo "=== Installing nuscenes-centerpoint (editable) ==="
pip install -e "${CP_DIR}"

# ----------------------------------------------------------------------
# 5. GT sampling database — symlink from PointPillars (already built)
#    Falls back to building from scratch if PointPillars hasn't been set up.
# ----------------------------------------------------------------------
echo "=== GT sampling database ==="
mkdir -p "${CP_DIR}/data"

if [ -f "${CP_GT}" ] || [ -L "${CP_GT}" ]; then
    echo "  GT database already present at ${CP_GT}, skipping"
elif [ -f "${PP_GT}" ]; then
    ln -s "${PP_GT}" "${CP_GT}"
    echo "  Symlinked ${CP_GT} -> ${PP_GT}"
else
    echo "  PointPillars GT database not found — building from scratch"
    cd "${CP_DIR}"
    python scripts/build_gt_database.py \
        --dataroot "${DATAROOT}" \
        --output "${CP_GT}"
fi

# ----------------------------------------------------------------------
# 6. Sanity import check
# ----------------------------------------------------------------------
echo "=== Sanity import check ==="
python -c "
import nuscenes_centerpoint
from nuscenes_centerpoint.data.class_mapping import CLASSES, NUM_CLASSES
from nuscenes_centerpoint.data.box_utils import ann_to_box_global
from nuscenes_centerpoint.preprocess.heatmap_assigner import assign_heatmap_targets, gaussian_radius, draw_gaussian
from nuscenes_centerpoint.models.centerpoint import CenterPointModel
from nuscenes_centerpoint.losses.losses import gaussian_focal_loss, masked_l1_loss
from nuscenes_centerpoint.inference.decode import decode_heatmap
from nuscenes_centerpoint.inference.nms import center_distance_nms
print(f'  imports OK — classes={CLASSES} num={NUM_CLASSES}')
"

echo
echo "=== Done! ==="
echo
echo "Next steps:"
echo
echo "  cd ${CP_DIR}"
echo
echo "  # Phase 1 sanity — visualize heatmap targets"
echo "  python scripts/visualize_heatmap_targets.py --dataroot ${DATAROOT}"
echo
echo "  # Mandatory gate 1 — overfit 1 sample (loss should approach ~0)"
echo "  python scripts/train.py --dataroot ${DATAROOT} --device cuda \\"
echo "      --overfit 1 --epochs 200"
echo
echo "  # Mandatory gate 2 — overfit 10 frames"
echo "  python scripts/train.py --dataroot ${DATAROOT} --device cuda \\"
echo "      --overfit 10 --epochs 100"
echo
echo "  # Full training (150 epochs)"
echo "  python scripts/train.py --dataroot ${DATAROOT} --device cuda"
echo
echo "  # Eval"
echo "  python scripts/eval.py --checkpoint checkpoints/latest.pt \\"
echo "      --dataroot ${DATAROOT} --device cuda \\"
echo "      --score-thresh 0.1 --iou-thresh 0.4 --num-viz 20"
echo
echo "  # TensorBoard"
echo "  tensorboard --logdir runs/ --port 6006 --host 0.0.0.0"
