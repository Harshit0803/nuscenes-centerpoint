"""Infer on a single nuScenes sample and visualize.

Usage:
    python scripts/infer_one_sample.py \
        --checkpoint checkpoints/latest.pt \
        --dataroot /home/harshit/nuScenes_data \
        --sample-idx 0
"""
from __future__ import annotations
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import torch
import yaml

from nuscenes_centerpoint.data.nuscenes_dataset import NuScenesCenterPointDataset
from nuscenes_centerpoint.data.collate import pointpillars_collate_fn
from nuscenes_centerpoint.models.centerpoint import CenterPointModel
from nuscenes_centerpoint.inference.decode import decode_heatmap
from nuscenes_centerpoint.inference.nms import center_distance_nms
from nuscenes_centerpoint.viz.bev_viz import plot_bev_predictions


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-sample CenterPoint inference + BEV viz")
    p.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    p.add_argument("--dataroot", required=True, help="nuScenes data root")
    p.add_argument("--config", default="configs/cp_car_ped_barrier.yaml")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--sample-idx", type=int, default=0)
    p.add_argument("--score-thresh", type=float, default=0.1)
    p.add_argument("--save-dir", default="outputs/infer/")
    p.add_argument("--log-wlh", action="store_true",
                   help="Apply exp() to wlh outputs — use for checkpoints trained with "
                        "log-space wlh targets (full_v5+). Omit for v2/v3/v4 checkpoints.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config) as f:
        config = yaml.safe_load(f)

    pc = config["point_cloud"]
    pil = config["pillar"]
    point_range = [
        pc["x_range"][0], pc["y_range"][0], pc["z_range"][0],
        pc["x_range"][1], pc["y_range"][1], pc["z_range"][1],
    ]
    pillar_config = {
        "x_size": pil["x_size"],
        "y_size": pil["y_size"],
        "max_points_per_pillar": pil["max_points_per_pillar"],
        "max_pillars": pil["max_pillars"],
    }

    # Val dataset — no augmentation, pillarized, no heatmap targets
    dataset = NuScenesCenterPointDataset(
        dataroot=args.dataroot,
        version=config["data"]["version"],
        split="val",
        point_range=point_range,
        do_pillarize=True,
        pillar_config=pillar_config,
        augment_config=None,
        do_heatmap_targets=False,
    )

    if args.sample_idx >= len(dataset):
        raise ValueError(
            f"sample_idx {args.sample_idx} out of range (dataset has {len(dataset)} samples)"
        )

    sample = dataset[args.sample_idx]
    batch = pointpillars_collate_fn([sample])

    # Load model
    model = CenterPointModel(config).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Epoch: {ckpt.get('epoch', 'unknown')}")

    # Move tensors to device
    for k in batch:
        if isinstance(batch[k], torch.Tensor):
            batch[k] = batch[k].to(device)

    # Inference
    with torch.no_grad():
        output = model(batch)

    # Decode + NMS
    all_boxes, all_scores, all_class_ids = decode_heatmap(
        output, score_thresh=args.score_thresh, log_wlh=args.log_wlh,
    )

    class_names = config["classes"]
    center_nms_cfg = config.get("center_nms", {})
    center_nms_thresholds: dict[int, float] = {}
    for i, name in enumerate(class_names):
        center_nms_thresholds[i] = center_nms_cfg.get(name, 2.0)

    boxes, scores, class_ids = center_distance_nms(
        all_boxes[0], all_scores[0], all_class_ids[0],
        dist_thresholds=center_nms_thresholds,
    )

    # Print detection table
    meta = sample["metadata"]
    print(f"\nSample idx {args.sample_idx} | scene: {meta['scene_name']} | "
          f"token: {meta['sample_token'][:8]}...")
    print(f"GT boxes: {sample['gt_boxes'].shape[0]} | Detections: {boxes.shape[0]}")
    print(f"\n{'#':<4} {'Class':<12} {'Score':>6} {'X':>7} {'Y':>7} "
          f"{'DX':>6} {'DY':>6} {'DZ':>6} {'Yaw':>6}")
    print("-" * 65)
    for i in range(boxes.shape[0]):
        b = boxes[i]
        cls_name = class_names[class_ids[i].item()]
        print(f"{i+1:<4} {cls_name:<12} {scores[i]:.2f}  "
              f"{b[0]:7.1f} {b[1]:7.1f} "
              f"{b[3]:6.2f} {b[4]:6.2f} {b[5]:6.2f} {b[6]:6.2f}")

    # Save BEV visualization
    save_path = str(save_dir / f"infer_sample_{args.sample_idx:04d}.png")
    plot_bev_predictions(
        points=sample["points"],
        gt_boxes=sample["gt_boxes"],
        pred_boxes=boxes.cpu(),
        pred_scores=scores.cpu(),
        pred_class_ids=class_ids.cpu(),
        gt_class_ids=sample["gt_labels"],
        class_names=class_names,
        iou_thresh=0.4,
        score_thresh=args.score_thresh,
        x_range=tuple(pc["x_range"]),
        y_range=tuple(pc["y_range"]),
        save_path=save_path,
    )
    print(f"\nBEV image saved to: {save_path}")


if __name__ == "__main__":
    main()
