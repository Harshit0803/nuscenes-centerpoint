"""CenterPoint training script with TensorBoard logging.

Training progression (strict -- each gate must pass before proceeding):
    1. --overfit 1:   single sample, loss must converge near zero
    2. --overfit 10:  mandatory gate -- if this fails, there's a bug
    3. --overfit 50:  further verification
    4. Full training: all train samples, 150 epochs

Key differences from PointPillars train.py:
    - No anchor generator or target assignment in training loop
    - Heatmap targets come from DataLoader (computed per-sample in dataset)
    - 4 loss components: heatmap (focal), offset (L1), wlh (L1), yaw (L1)
    - Center-distance NMS replaces IoU-based NMS (at eval time, not here)

Usage:
    # Overfit 1 sample (sanity check)
    python scripts/train.py --dataroot /workspace/data/nuscenes --device cuda --overfit 1 --epochs 200

    # Overfit 10 frames (mandatory gate)
    python scripts/train.py --dataroot /workspace/data/nuscenes --device cuda --overfit 10 --epochs 100

    # Full training
    python scripts/train.py --dataroot /workspace/data/nuscenes --device cuda

    # Resume from checkpoint
    python scripts/train.py --dataroot /workspace/data/nuscenes --device cuda --resume checkpoints/latest.pt

TensorBoard:
    tensorboard --logdir runs/ --bind_all
    # SSH tunnel: ssh -L 6006:localhost:6006 root@<pod-ip> -p <port> -i ~/.ssh/id_ed25519
"""
import argparse
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from nuscenes_centerpoint.data.nuscenes_dataset import NuScenesCenterPointDataset
from nuscenes_centerpoint.data.collate import pointpillars_collate_fn
from nuscenes_centerpoint.models.centerpoint import CenterPointModel
from nuscenes_centerpoint.losses.losses import compute_centerpoint_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CenterPoint on nuScenes")
    parser.add_argument("--config", type=str, default="configs/cp_car_ped_barrier.yaml")
    parser.add_argument("--dataroot", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--overfit", type=int, default=0,
                        help="Overfit on N samples (0 = full training)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override config epochs")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override config batch size")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--run-name", type=str, default=None,
                        help="TensorBoard run name (default: auto-generated)")
    parser.add_argument("--log-interval", type=int, default=1,
                        help="Log to TensorBoard every N steps")
    parser.add_argument("--save-interval", type=int, default=10,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Override config num_workers")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable augmentation (for debugging or overfit tests)")
    return parser.parse_args()


def check_gt_database(config: dict) -> None:
    """Warn if GT database is missing and suggest symlink."""
    aug_cfg = config.get("augmentation", {})
    if not aug_cfg.get("enabled", False):
        return
    gt_db_path = aug_cfg.get("gt_database_path")
    if gt_db_path:
        db_path = Path(gt_db_path)
        if not db_path.is_absolute():
            db_path = Path(__file__).parent.parent / db_path
        if not db_path.exists():
            print(f"WARNING: GT database not found: {db_path}")
            print("  GT sampling augmentation will be disabled.")
            print("  To enable, create a symlink:")
            print(f"    ln -sf ../pointpillars/data/gt_database.pkl data/gt_database.pkl")
            print()


def build_dataloader(
    config: dict,
    dataroot: str,
    split: str,
    batch_size: int,
    num_workers: int,
    overfit: int = 0,
    no_augment: bool = False,
) -> DataLoader:
    """Build DataLoader with pillarization and heatmap targets enabled."""
    pc = config["point_cloud"]
    pil = config["pillar"]

    point_range = [
        pc["x_range"][0], pc["y_range"][0], pc["z_range"][0],
        pc["x_range"][1], pc["y_range"][1], pc["z_range"][1],
    ]

    pillar_config = {
        "x_range": pc["x_range"],
        "y_range": pc["y_range"],
        "z_range": pc["z_range"],
        "x_size": pil["x_size"],
        "y_size": pil["y_size"],
        "max_points_per_pillar": pil["max_points_per_pillar"],
        "max_pillars": pil["max_pillars"],
    }

    # Augmentation: only for training, disabled for overfit and val
    augment_config = None
    if split == "train" and not no_augment:
        aug_cfg = config.get("augmentation", {})
        if aug_cfg.get("enabled", False):
            augment_config = aug_cfg

    dataset = NuScenesCenterPointDataset(
        dataroot=dataroot,
        version=config["data"]["version"],
        split=split,
        point_range=point_range,
        do_pillarize=True,
        pillar_config=pillar_config,
        augment_config=augment_config,
        do_heatmap_targets=True,
    )

    if overfit > 0:
        indices = list(range(min(overfit, len(dataset))))
        dataset = Subset(dataset, indices)

    shuffle = split == "train"
    drop_last = split == "train" and overfit == 0

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=pointpillars_collate_fn,
        pin_memory=True,
        drop_last=drop_last,
    )


def generate_run_name(args: argparse.Namespace) -> str:
    """Generate descriptive TensorBoard run name."""
    if args.run_name:
        return args.run_name
    if args.overfit > 0:
        return f"overfit_{args.overfit}"
    return "full_train"


# Keys that are tensors and should be moved to device.
# metadata is a list of dicts -- must NOT be moved.
# gt_boxes and gt_labels are lists of variable-length tensors -- keep as lists.
_TENSOR_KEYS = frozenset([
    "pillar_features",
    "pillar_coords",
    "num_points_per_pillar",
    "num_pillars",
    "heatmap",
    "offset",
    "wlh_target",
    "yaw_target",
    "reg_mask",
])


def batch_to_device(batch: dict, device: torch.device) -> dict:
    """Move fixed-size tensor fields to device, leave lists and metadata on CPU."""
    for key in _TENSOR_KEYS:
        if key in batch:
            batch[key] = batch[key].to(device)
    return batch


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    loss_config: dict,
    device: torch.device,
    epoch: int,
    global_step: int,
    writer: SummaryWriter,
    log_interval: int,
) -> tuple[float, int]:
    """Train for one epoch. Returns (avg_loss, updated_global_step)."""
    model.train()

    epoch_total = 0.0
    epoch_hm = 0.0
    epoch_off = 0.0
    epoch_wlh = 0.0
    epoch_yaw = 0.0
    num_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        batch = batch_to_device(batch, device)

        # Forward pass -- model reads pillar_* keys from batch
        output = model(batch)

        # Loss -- targets (heatmap, offset, wlh_target, yaw_target, reg_mask) are in batch
        total_loss, loss_dict = compute_centerpoint_loss(output, batch, loss_config)

        # Backward + optimize
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        scheduler.step()

        # Accumulate for epoch stats
        epoch_total += loss_dict["total_loss"]
        epoch_hm += loss_dict["heatmap_loss"]
        epoch_off += loss_dict["offset_loss"]
        epoch_wlh += loss_dict["wlh_loss"]
        epoch_yaw += loss_dict["yaw_loss"]
        num_batches += 1
        global_step += 1

        # TensorBoard per-step logging
        if global_step % log_interval == 0:
            writer.add_scalar("step/total_loss", loss_dict["total_loss"], global_step)
            writer.add_scalar("step/heatmap_loss", loss_dict["heatmap_loss"], global_step)
            writer.add_scalar("step/offset_loss", loss_dict["offset_loss"], global_step)
            writer.add_scalar("step/wlh_loss", loss_dict["wlh_loss"], global_step)
            writer.add_scalar("step/yaw_loss", loss_dict["yaw_loss"], global_step)
            writer.add_scalar("step/lr", scheduler.get_last_lr()[0], global_step)

        # Console output (~5 times per epoch)
        if batch_idx % max(1, len(dataloader) // 5) == 0:
            print(
                f"  [{batch_idx+1}/{len(dataloader)}] "
                f"loss={loss_dict['total_loss']:.4f} "
                f"(hm={loss_dict['heatmap_loss']:.4f} "
                f"off={loss_dict['offset_loss']:.4f} "
                f"wlh={loss_dict['wlh_loss']:.4f} "
                f"yaw={loss_dict['yaw_loss']:.4f}) "
                f"lr={scheduler.get_last_lr()[0]:.6f}"
            )

    # Epoch-level TensorBoard logging
    n = max(num_batches, 1)
    avg_loss = epoch_total / n
    writer.add_scalar("epoch/total_loss", avg_loss, epoch)
    writer.add_scalar("epoch/heatmap_loss", epoch_hm / n, epoch)
    writer.add_scalar("epoch/offset_loss", epoch_off / n, epoch)
    writer.add_scalar("epoch/wlh_loss", epoch_wlh / n, epoch)
    writer.add_scalar("epoch/yaw_loss", epoch_yaw / n, epoch)
    writer.add_scalar("epoch/lr", scheduler.get_last_lr()[0], epoch)

    # Train side of train-vs-val combined charts. Val side is added in validate().
    # Each add_scalars call writes a sub-tag (compare/total_loss/train), so TB
    # overlays the train and val curves in a single panel.
    writer.add_scalars("compare/total_loss", {"train": avg_loss}, epoch)
    writer.add_scalars("compare/heatmap_loss", {"train": epoch_hm / n}, epoch)
    writer.add_scalars("compare/offset_loss", {"train": epoch_off / n}, epoch)
    writer.add_scalars("compare/wlh_loss", {"train": epoch_wlh / n}, epoch)
    writer.add_scalars("compare/yaw_loss", {"train": epoch_yaw / n}, epoch)

    return avg_loss, global_step


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    loss_config: dict,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter,
) -> float:
    """Run validation and log metrics. Returns avg val loss."""
    model.eval()

    total_loss = 0.0
    total_hm = 0.0
    total_off = 0.0
    total_wlh = 0.0
    total_yaw = 0.0
    num_batches = 0

    for batch in dataloader:
        batch = batch_to_device(batch, device)
        output = model(batch)
        _, loss_dict = compute_centerpoint_loss(output, batch, loss_config)

        total_loss += loss_dict["total_loss"]
        total_hm += loss_dict["heatmap_loss"]
        total_off += loss_dict["offset_loss"]
        total_wlh += loss_dict["wlh_loss"]
        total_yaw += loss_dict["yaw_loss"]
        num_batches += 1

    n = max(num_batches, 1)
    avg_loss = total_loss / n
    writer.add_scalar("val/total_loss", avg_loss, epoch)
    writer.add_scalar("val/heatmap_loss", total_hm / n, epoch)
    writer.add_scalar("val/offset_loss", total_off / n, epoch)
    writer.add_scalar("val/wlh_loss", total_wlh / n, epoch)
    writer.add_scalar("val/yaw_loss", total_yaw / n, epoch)

    # Val side of train-vs-val combined charts. Train side is added in train_one_epoch().
    writer.add_scalars("compare/total_loss", {"val": avg_loss}, epoch)
    writer.add_scalars("compare/heatmap_loss", {"val": total_hm / n}, epoch)
    writer.add_scalars("compare/offset_loss", {"val": total_off / n}, epoch)
    writer.add_scalars("compare/wlh_loss", {"val": total_wlh / n}, epoch)
    writer.add_scalars("compare/yaw_loss", {"val": total_yaw / n}, epoch)

    print(f"  Val loss={avg_loss:.4f}")
    return avg_loss


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    global_step: int,
    best_loss: float,
    config: dict,
) -> None:
    """Save training checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "global_step": global_step,
        "best_loss": best_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "config": config,
    }, path)
    print(f"  Checkpoint saved: {path}")


def main() -> None:
    args = parse_args()

    # Load config
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = Path(__file__).parent.parent / config_path
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Override config with CLI args
    train_cfg = config["train"]
    epochs = args.epochs if args.epochs is not None else train_cfg["epochs"]
    batch_size = args.batch_size if args.batch_size is not None else train_cfg["batch_size"]
    num_workers = args.num_workers if args.num_workers is not None else train_cfg["num_workers"]
    pct_start = train_cfg.get("pct_start", 0.1)
    device = torch.device(args.device)

    # Auto-disable augmentation for overfit tests
    no_augment = args.no_augment or args.overfit > 0

    # Check GT database availability
    if not no_augment:
        check_gt_database(config)

    print("=" * 60)
    print("CenterPoint Training")
    print("=" * 60)
    print(f"Device:     {device}")
    print(f"Epochs:     {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Overfit:    {args.overfit if args.overfit > 0 else 'off (full training)'}")
    print(f"Augment:    {'OFF' if no_augment else 'ON'}")
    print(f"Warmup:     {pct_start * 100:.0f}% of {epochs} epochs")
    print(f"Workers:    {num_workers}")
    print(f"Config:     {config_path}")
    print(f"Dataroot:   {args.dataroot}")
    print("=" * 60)

    # Build data
    train_loader = build_dataloader(
        config, args.dataroot, "train", batch_size, num_workers, args.overfit,
        no_augment=no_augment,
    )
    # Skip validation during overfit
    val_loader = None
    if args.overfit == 0:
        val_loader = build_dataloader(
            config, args.dataroot, "val", batch_size, num_workers,
            no_augment=True,  # never augment validation
        )

    print(f"Train samples: {len(train_loader.dataset)}")
    if val_loader:
        print(f"Val samples:   {len(val_loader.dataset)}")

    # Build model
    model = CenterPointModel(config).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params:  {param_count:,}")

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
    )

    # OneCycleLR: ramps up to max_lr then anneals down
    total_steps = epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=train_cfg["max_lr"],
        total_steps=total_steps,
        pct_start=pct_start,
        anneal_strategy="cos",
    )

    # Resume from checkpoint
    start_epoch = 0
    global_step = 0
    best_loss = float("inf")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["global_step"]
        best_loss = ckpt["best_loss"]
        print(f"Resumed from epoch {start_epoch}, step {global_step}, best_loss={best_loss:.4f}")

    # TensorBoard
    run_name = generate_run_name(args)
    log_dir = Path("runs") / run_name
    writer = SummaryWriter(log_dir=str(log_dir))
    print(f"TensorBoard:   {log_dir}")
    print("=" * 60)

    # Checkpoint dir
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    loss_config = config["loss"]

    # Training loop
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        print(f"\nEpoch {epoch+1}/{epochs}")

        avg_loss, global_step = train_one_epoch(
            model, train_loader, optimizer, scheduler,
            loss_config, device, epoch, global_step, writer, args.log_interval,
        )
        elapsed = time.time() - t0
        print(f"  Train loss={avg_loss:.4f} ({elapsed:.1f}s)")

        # Validation
        if val_loader is not None:
            # Full training mode: best.pt tracks val_loss, saved on val epochs only.
            # best_loss must NOT be overwritten by train loss on non-val epochs —
            # otherwise train (always lower) poisons best_loss and val_loss < best_loss
            # is never true, so best.pt is never written. This bug aborted full_v2 on
            # 2026-04-07 and required recovery via periodic epoch_N.pt snapshots.
            if (epoch + 1) % 5 == 0:
                val_loss = validate(
                    model, val_loader, loss_config, device, epoch, writer,
                )
                # Monitor train/val loss ratio
                if avg_loss > 1e-6:
                    ratio = val_loss / avg_loss
                    writer.add_scalar("monitor/train_val_ratio", ratio, epoch)
                    print(f"  Train/Val ratio: {ratio:.1f}x")
                is_best = val_loss < best_loss
                if is_best:
                    best_loss = val_loss
                    save_checkpoint(
                        ckpt_dir / "best.pt",
                        model, optimizer, scheduler, epoch, global_step, best_loss, config,
                    )
        else:
            # Overfit mode (no val_loader): track training loss as "best".
            is_best = avg_loss < best_loss
            if is_best:
                best_loss = avg_loss

        # Periodic checkpoint
        if (epoch + 1) % args.save_interval == 0:
            save_checkpoint(
                ckpt_dir / f"epoch_{epoch+1:04d}.pt",
                model, optimizer, scheduler, epoch, global_step, best_loss, config,
            )

        # Always save latest
        save_checkpoint(
            ckpt_dir / "latest.pt",
            model, optimizer, scheduler, epoch, global_step, best_loss, config,
        )

        writer.flush()

    writer.close()
    print(f"\nTraining complete. Best loss: {best_loss:.4f}")
    print(f"Checkpoints in: {ckpt_dir}")
    print(f"TensorBoard logs in: {log_dir}")


if __name__ == "__main__":
    main()
