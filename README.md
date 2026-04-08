# CenterPoint — Stage 3: Anchor-Free Heatmap Detection

Stage 3 of the [`nuscenes-lane-stack`](../) multi-stage 3D perception project.
Builds a CenterPoint-style anchor-free detector on nuScenes mini, directly following
Stage 2 (PointPillars). The front-end pipeline is identical — only the target assigner,
head, losses, and decoder change.

## How This Was Built

Not a clone of the [official det3d CenterPoint codebase](https://github.com/tianweiy/CenterPoint).
Built by reusing the existing PointPillars-style LiDAR pipeline (PFN encoder → scatter → 2D backbone → FPN neck)
and replacing only the detection logic. The front-end is identical to Stage 2 — only the head,
label assignment, losses, and decoder changed.

This makes the comparison cleaner: since the backbone family is held constant, the +68% mAP gain is
attributable to the detection strategy, not hidden stack differences.

> *"I didn't reproduce their repo. I reproduced the idea in my own stack."*

**Resume wording:** Built a CenterPoint-inspired center-based BEV detector on top of a custom
PointPillars-style LiDAR pipeline, isolating the effect of anchor-free detection on nuScenes mini.

## Why CenterPoint After PointPillars

PointPillars Stage 2 plateaued at **7.3% car AP** due to the anchor yaw double-penalty.
Anchors sit at 0°/90°; a car at 45° forces simultaneous large yaw residual AND large
center residual → two gradients fighting each other. CenterPoint solves this directly:

- **Heatmap peaks are rotation-invariant** — the Gaussian target is isotropic, so a car
  at any angle produces the same supervision signal at its center pixel
- **Yaw predicted independently** at the peak pixel — no coupling to center prediction
- **No anchor matching** — every GT box supervises exactly one pixel

## Results

| Model | car AP | ped AP | mAP | Notes |
|---|---|---|---|---|
| Stage 0 baseline | — | — | 6.5% prec | Classical BEV, no learning |
| PointPillars | 7.3% | 19.4% | 6.7% | Anchor yaw double-penalty ceiling |
| CenterPoint full_v2 | 10.0% | 34.3% | 11.08% | bs=8, 103 epochs |
| CenterPoint full_v3 | **11.93%** | **33.12%** | **11.26%** | bs=16, 150 epochs, best@ep69 |

**+68% mAP improvement over PointPillars.** Car AP gained +4.6pp, pedestrian nearly doubled.

## BEV Prediction Comparison — Same Scene

Both images show the **same validation frame** (sample index 0009). GT boxes in yellow,
predictions color-coded: green = TP, red = FP, orange = FN (unmatched GT).

| PointPillars | CenterPoint (full_v3) |
|:---:|:---:|
| ![PointPillars BEV](docs/bev_0009_pointpillars.png) | ![CenterPoint BEV](docs/bev_0009_centerpoint_v3.png) |

**What to notice:**
- CenterPoint recovers more pedestrians (green clusters top-left and right) — anchor-based
  ped detection was limited by fixed anchor sizes
- PointPillars has more scattered red FP car boxes at far range — anchor regression at
  large yaw angles produces noisy outputs
- CenterPoint car detections are tighter to GT (less offset error) — no anchor encoding

## Loss Curves — full_v3 (150 epochs)

![Train vs Val Loss](docs/loss_curves_v3_total.png)

Val loss plateaus at ~ep25, best checkpoint at ep69 (val loss 3.49). Train loss continues
descending — the model is **data-limited** (324 nuScenes mini training samples), not
capacity-limited. This is the fundamental ceiling without augmentation improvements.

![Component Losses](docs/loss_curves_v3_components.png)

## Architecture

```
Raw LiDAR (34k pts/scan)
    → range filter [-50,50]m BEV
    → pillarize (0.25m grid, 9-dim features, max 12k pillars)
    → PillarFeatureNet (Conv1d → BN → ReLU → max-pool) → 64-dim per pillar
    → scatter to (64, 400, 400) pseudo-image
    → 2D CNN backbone (3 blocks, stride 2 each)
    → FPN neck (3× upsample + concat) → (384, 200, 200)
    → CenterHead: 4 parallel branches
         heatmap: (num_classes, 200, 200) — Gaussian focal supervision
         offset:  (2, 200, 200) — sub-pixel center correction
         wlh:     (3, 200, 200) — box dims (raw meters v2/v3; log-meters v5+)
         yaw:     (2, 200, 200) — sin(yaw), cos(yaw)
    → peak extraction (local maxpool NMS)
    → center-distance NMS (per-class radius thresholds)
    → [x, y, z, dx, dy, dz, yaw] boxes
```

## Key Design Decisions

### Gaussian Heatmap Targets
Each GT box center `(cx, cy)` projects to heatmap pixel space at stride 2 (200×200).
A Gaussian blob is rendered with radius computed from box size:
`r = gaussian_radius((dx/vx/stride, dy/vy/stride), min_overlap=0.7)`.
The Gaussian falloff ensures pixels near GT centers are down-weighted in the negative
loss branch — near-miss predictions are penalized less than predictions in empty space.

### Gaussian Focal Loss
```
L_pos = -(1-p)^α * log(p)            at GT center pixels (target=1)
L_neg = -(1-y)^β * p^α * log(1-p)   at all other pixels
```
`α` controls ghost suppression in **both** branches. `β` down-weights falloff pixels
(where `y > 0`) in the negative branch only — zero effect on empty space (`y=0`).
Default: α=2.0, β=4.0.

### Log-Space wlh Regression (v5+)
wlh head predicts `log(dx), log(dy), log(dz)`. L1 in log-space ≈ relative error
(Taylor: `log(1+δ)≈δ`). A 0.5m error on a 0.7m pedestrian gets 6.75× more penalty
than on a 6m truck — scale-normalized without needing `wlh_weight` hacks.
Decoded with `.exp()` at inference (use `--log-wlh` flag — see Quick Start).

### sin/cos Yaw Encoding
Predict `(sin(yaw), cos(yaw))`, recover with `atan2(sin, cos)`.
Direct angle regression has a discontinuity at ±π — sin/cos avoids it entirely.

### Center-Distance NMS
No Shapely polygon math. Suppress if center distance < threshold:
car=2.0m | pedestrian=0.5m | barrier=1.0m | truck=3.0m.
Per-class thresholds because car radius ~2m vs ped ~0.4m — single threshold can't cover both.

## Training History

| Run | BS | Best EP | Val Loss | car | ped | mAP | Key change |
|---|---|---|---|---|---|---|---|
| full_v1 | 24 | — | stuck@9.21 | — | — | — | BN mismatch (13 batches/ep) |
| full_v2 | 8 | 70 | ~3.95 | 10.0% | 34.3% | 11.08% | Baseline |
| full_v3 | 16 | 69 | 3.49 | **11.93%** | **33.12%** | **11.26%** | Linear LR scaling — best |
| full_v4 | 16 | 49 | 3.26 | 12.03% | 26.82% | 9.71% | REGRESSION — ped sampling 18 |

**full_v1 failure:** batch_size=24 gave only 13 batches/epoch. BatchNorm running
statistics computed from 13 batches are unreliable → train/val distribution gap →
val loss stuck at 9.21 (`-log(1e-4)`, the focal loss clamp ceiling). Fixed by
reducing batch size to increase batches-per-epoch.

**full_v4 regression:** pedestrian GT sampling 18 exceeded scene density ceiling.
Training sees ~18 peds/scene; val has 0–3 natural peds. Model memorized dense ped
distribution → catastrophic ped drop (-6.3pp) on val. Safe upper bound: ~13.
Config reverted to v3 values (ped sampling 10, focal_alpha 2.0) after this run.

## Checkpoint Compatibility

Several changes were made to `heatmap_assigner.py` and `decode.py` during v5 prep.
Here is what changed, whether it affects eval, and how to run each checkpoint correctly:

| Change | Affects training | Affects eval |
|---|---|---|
| `heatmap_assigner.py`: wlh targets now `log(meters)` | Yes | **No** — target generation runs only during training |
| `decode.py`: `.exp()` gated by `log_wlh` flag | No | Yes — default `False` (raw meters), safe for v3 |
| `configs/`: `wlh_weight`, `focal_alpha`, `gt_sampling` | Yes | **No** — loss weights and sampling only affect training |

**Bottom line: running v3 checkpoint requires no changes.** The decoder defaults to raw meters (`log_wlh=False`).
Only v5+ checkpoints (trained with log targets) need `--log-wlh`.

| Checkpoint | wlh encoding | eval command |
|---|---|---|
| full_v2, full_v3, full_v4 | raw meters | no extra flag |
| full_v5+ | log-space | add `--log-wlh` |

## Repo Structure

```
centerpoint/
├── configs/
│   └── cp_car_ped_barrier.yaml      # all hyperparameters
├── docs/                            # tracked images for README
│   ├── bev_0009_centerpoint_v3.png
│   ├── bev_0009_pointpillars.png
│   ├── loss_curves_v3_total.png
│   └── loss_curves_v3_components.png
├── scripts/
│   ├── train.py                     # training loop + TensorBoard
│   ├── eval.py                      # val loop → AP table + BEV images
│   ├── export_loss_curves.py        # TensorBoard → PNG loss curves
│   └── infer_one_sample.py          # single sample visualization
├── src/nuscenes_centerpoint/
│   ├── data/                        # dataset, class mapping, box utils, collate
│   ├── preprocess/
│   │   ├── range_filter.py          # point cloud clipping
│   │   ├── pillarize.py             # 9-dim pillar features
│   │   └── heatmap_assigner.py      # Gaussian heatmap target generation
│   ├── models/
│   │   ├── pillar_encoder.py        # PillarFeatureNet
│   │   ├── backbone2d.py            # 3-block 2D CNN
│   │   ├── neck.py                  # FPN upsample + concat
│   │   ├── center_head.py           # 4 parallel regression heads
│   │   └── centerpoint.py           # end-to-end model
│   ├── losses/losses.py             # Gaussian focal + masked L1
│   ├── inference/
│   │   ├── decode.py                # peak extraction + per-class thresholds
│   │   └── nms.py                   # center-distance NMS
│   └── eval/metrics.py             # AP@BEV-IoU
└── outputs/                         # gitignored — generated locally
    ├── eval_full_v3_best/
    └── loss_curves_full_v3/
```

## Quick Start

```bash
conda activate adas
pip install -e .
pip install -e ../nuscenes_frame_io

# Eval — v2/v3/v4 checkpoint (raw meter wlh)
python scripts/eval.py \
    --checkpoint checkpoints/full_v3_best_ep69.pt \
    --dataroot /home/harshit/nuScenes_data \
    --device cuda --score-thresh 0.1 --iou-thresh 0.4 --num-viz 20

# Eval — v5+ checkpoint (log-space wlh, add --log-wlh)
python scripts/eval.py \
    --checkpoint checkpoints/full_v5_best.pt \
    --dataroot /home/harshit/nuScenes_data \
    --device cuda --score-thresh 0.1 --iou-thresh 0.4 --num-viz 20 --log-wlh

# Eval with per-class thresholds (recover far-distance cars)
python scripts/eval.py \
    --checkpoint checkpoints/full_v3_best_ep69.pt \
    --dataroot /home/harshit/nuScenes_data \
    --device cuda \
    --per-class-thresh 'car:0.05,pedestrian:0.1,barrier:0.1,truck:0.1' \
    --iou-thresh 0.4 --num-viz 20

# Training (RunPod)
python scripts/train.py \
    --dataroot /workspace/data/nuscenes \
    --device cuda --run-name full_v5
```

## Next Stage

**Stage 4 — BEVFusion (mini):** LiDAR + camera fusion on nuScenes mini.
- Lift camera images into BEV space (LSS / BEVDet approach)
- Fuse with LiDAR BEV features via cross-attention
- Z-head added to CenterPoint for LiDAR→camera projection
- Still nuScenes mini — extracting the fusion learning, not scale
