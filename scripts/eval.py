"""Evaluate CenterPoint checkpoint on nuScenes val split.

Usage:
    python scripts/eval.py \
        --checkpoint checkpoints/latest.pt \
        --dataroot /home/harshit/nuScenes_data \
        --device cuda \
        --num-viz 10
"""
from __future__ import annotations
import argparse
import random
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from nuscenes_centerpoint.data.nuscenes_dataset import NuScenesCenterPointDataset
from nuscenes_centerpoint.data.collate import pointpillars_collate_fn
from nuscenes_centerpoint.models.centerpoint import CenterPointModel
from nuscenes_centerpoint.inference.decode import decode_heatmap
from nuscenes_centerpoint.inference.nms import center_distance_nms
from nuscenes_centerpoint.eval.metrics import DetectionEvaluator
from nuscenes_centerpoint.viz.bev_viz import plot_bev_predictions


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate CenterPoint on val split")
    p.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    p.add_argument("--dataroot", required=True, help="nuScenes data root")
    p.add_argument("--config", default="configs/cp_car_ped_barrier.yaml")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--iou-thresh", type=float, default=0.4)
    p.add_argument("--score-thresh", type=float, default=0.1,
                   help="Heatmap peak score threshold for decode (global, all classes)")
    p.add_argument("--per-class-thresh", default=None,
                   help="Per-class score thresholds as comma-separated CLASS:THRESH pairs, "
                        "e.g. 'car:0.05,pedestrian:0.1,barrier:0.1,truck:0.1'. "
                        "Overrides --score-thresh when provided.")
    p.add_argument("--save-dir", default="outputs/eval/")
    p.add_argument("--num-viz", type=int, default=10,
                   help="Number of random val samples to save as BEV images")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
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

    # Val dataset — NO augmentation, pillarized, no heatmap targets (inference only)
    val_dataset = NuScenesCenterPointDataset(
        dataroot=args.dataroot,
        version=config["data"]["version"],
        split="val",
        point_range=point_range,
        do_pillarize=True,
        pillar_config=pillar_config,
        augment_config=None,
        do_heatmap_targets=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=pointpillars_collate_fn,
        pin_memory=(args.device == "cuda"),
    )

    # Model
    model = CenterPointModel(config).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Epoch: {ckpt.get('epoch', 'unknown')}")

    # Build center-distance NMS thresholds from config
    class_names = config["classes"]
    num_classes = len(class_names)
    center_nms_cfg = config.get("center_nms", {})
    center_nms_thresholds: dict[int, float] = {}
    for i, name in enumerate(class_names):
        center_nms_thresholds[i] = center_nms_cfg.get(name, 2.0)

    # Build score threshold: per-class dict or global float
    score_thresh: dict[int, float] | float
    if args.per_class_thresh is not None:
        name_to_id = {name: i for i, name in enumerate(class_names)}
        score_thresh = {}
        for pair in args.per_class_thresh.split(","):
            cls_name, thresh_str = pair.strip().split(":")
            cls_name = cls_name.strip()
            if cls_name not in name_to_id:
                raise ValueError(
                    f"Unknown class '{cls_name}' in --per-class-thresh. "
                    f"Valid classes: {class_names}"
                )
            score_thresh[name_to_id[cls_name]] = float(thresh_str)
        # Fill any missing classes with the global score-thresh fallback
        for i in range(num_classes):
            if i not in score_thresh:
                score_thresh[i] = args.score_thresh
        print(f"Per-class score thresholds: { {class_names[i]: v for i, v in score_thresh.items()} }")
    else:
        score_thresh = args.score_thresh

    # Select which samples get BEV images saved
    viz_indices = set(random.sample(
        range(len(val_dataset)), min(args.num_viz, len(val_dataset))
    ))

    evaluator = DetectionEvaluator(num_classes=num_classes, class_names=class_names)
    print(f"\nEvaluating {len(val_dataset)} val samples...")

    samples_done = 0
    with torch.no_grad():
        for batch in val_loader:
            B = batch["pillar_features"].shape[0]

            # Move tensors to device (skip metadata lists)
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)

            output = model(batch)

            # Decode — returns per-sample lists
            all_boxes, all_scores, all_class_ids = decode_heatmap(
                output, score_thresh=score_thresh, log_wlh=args.log_wlh,
            )

            # NMS + metrics per sample
            for i in range(B):
                boxes, scores, class_ids = center_distance_nms(
                    all_boxes[i], all_scores[i], all_class_ids[i],
                    dist_thresholds=center_nms_thresholds,
                )

                gt_boxes = batch["gt_boxes"][i].to(device)
                gt_class_ids = batch["gt_labels"][i].to(device)
                evaluator.update(
                    boxes, scores, class_ids,
                    gt_boxes, gt_class_ids,
                    args.iou_thresh,
                )

                sample_idx = samples_done + i
                if sample_idx in viz_indices:
                    save_path = str(save_dir / f"bev_{sample_idx:04d}.png")
                    plot_bev_predictions(
                        points=batch["points"][i],
                        gt_boxes=gt_boxes.cpu(),
                        pred_boxes=boxes.cpu(),
                        pred_scores=scores.cpu(),
                        pred_class_ids=class_ids.cpu(),
                        gt_class_ids=gt_class_ids.cpu(),
                        class_names=class_names,
                        iou_thresh=args.iou_thresh,
                        score_thresh=0.3,
                        x_range=tuple(pc["x_range"]),
                        y_range=tuple(pc["y_range"]),
                        save_path=save_path,
                    )

            samples_done += B
            if samples_done % 20 == 0:
                print(f"  [{samples_done}/{len(val_dataset)}]")

    # Print results table
    results = evaluator.compute()
    print(f"\n{'Class':<16} {'AP@{:.1f}'.format(args.iou_thresh):>8}")
    print("-" * 28)
    for cls_name in class_names:
        print(f"{cls_name:<16} {results[cls_name]:>8.4f}")
    print("-" * 28)
    print(f"{'mAP':<16} {results['mAP']:>8.4f}")
    print(f"\nPointPillars baselines: car 7.3%, ped 19.4%, mAP 6.7%")
    print(f"Stage 0 baseline: precision ~6.5%")
    print(f"BEV images ({len(viz_indices)} samples) saved to: {save_dir}")


if __name__ == "__main__":
    main()
