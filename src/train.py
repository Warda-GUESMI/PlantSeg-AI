"""Train a U-Net for binary segmentation of diseased plant regions.

The best model (highest validation Dice) is saved to the output directory
together with the training history and the final test metrics.

Training can be stopped at any time with Ctrl+C: the best model so far is
kept, the test metrics are computed and the results are written. A stopped
run can be continued with --resume.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import PlantSegDataset
from metrics import CombinedLoss, calculate_metrics
from model import build_model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a U-Net for plant disease segmentation."
    )
    parser.add_argument("--data-dir", default="data/plantseg")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Total number of epochs to reach.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=8,
                        help="Early stopping patience (epochs).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", action="store_true",
                        help="Start from ImageNet encoder weights.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from the saved best model.")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def augment(images, masks):
    """Random horizontal and vertical flips, applied per sample."""

    flip_h = torch.rand(images.size(0), device=images.device) < 0.5
    flip_v = torch.rand(images.size(0), device=images.device) < 0.5

    images = images.clone()
    masks = masks.clone()

    images[flip_h] = images[flip_h].flip(-1)
    masks[flip_h] = masks[flip_h].flip(-1)
    images[flip_v] = images[flip_v].flip(-2)
    masks[flip_v] = masks[flip_v].flip(-2)

    return images, masks


def make_grad_scaler(use_amp):
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def run_epoch(model, loader, criterion, device, optimizer=None,
              scaler=None, use_amp=False, augment_data=False):

    training = optimizer is not None
    model.train(training)

    totals = {"loss": 0.0, "dice": 0.0, "iou": 0.0}
    count = 0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        if training and augment_data:
            images, masks = augment(images, masks)

        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
            logits = logits.float()
            loss = criterion(logits, masks)

        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        batch_metrics = calculate_metrics(logits.detach(), masks)
        batch_size = images.size(0)

        totals["loss"] += loss.item() * batch_size
        totals["dice"] += batch_metrics["dice"] * batch_size
        totals["iou"] += batch_metrics["iou"] * batch_size
        count += batch_size

    return {key: value / count for key, value in totals.items()}


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device}")

    train_set = PlantSegDataset(args.data_dir, "train", args.image_size)
    val_set = PlantSegDataset(args.data_dir, "val", args.image_size)
    print(f"Train: {len(train_set)} images | Val: {len(val_set)} images")

    loader_args = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_model.pth"

    start_epoch = 1
    best_dice = -1.0

    if args.resume:
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Cannot resume: {checkpoint_path} does not exist."
            )
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if checkpoint.get("image_size") != args.image_size:
            raise ValueError(
                f"The saved model was trained with image size "
                f"{checkpoint.get('image_size')}, but --image-size is "
                f"{args.image_size}."
            )
        model = build_model().to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_dice = float(checkpoint["best_val_dice"])
        print(
            f"Resuming after epoch {start_epoch - 1} "
            f"(best val dice {best_dice:.4f})"
        )
    else:
        model = build_model(
            encoder_weights="imagenet" if args.pretrained else None
        ).to(device)

    criterion = CombinedLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )
    scaler = make_grad_scaler(use_amp)

    history = []
    epochs_without_improvement = 0

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            train_metrics = run_epoch(
                model, train_loader, criterion, device,
                optimizer=optimizer, scaler=scaler,
                use_amp=use_amp, augment_data=True,
            )
            val_metrics = run_epoch(
                model, val_loader, criterion, device, use_amp=use_amp
            )
            scheduler.step(val_metrics["dice"])

            history.append({
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
                "lr": optimizer.param_groups[0]["lr"],
            })

            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"train loss {train_metrics['loss']:.4f} "
                f"dice {train_metrics['dice']:.4f} | "
                f"val loss {val_metrics['loss']:.4f} "
                f"dice {val_metrics['dice']:.4f} "
                f"iou {val_metrics['iou']:.4f}"
            )

            if val_metrics["dice"] > best_dice:
                best_dice = val_metrics["dice"]
                epochs_without_improvement = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "image_size": int(args.image_size),
                        "epoch": int(epoch),
                        "best_val_dice": float(best_dice),
                    },
                    checkpoint_path,
                )
                print(f"  -> new best model saved (val dice {best_dice:.4f})")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    print("Early stopping: no improvement on validation Dice.")
                    break
    except KeyboardInterrupt:
        print("\nTraining stopped by the user. Keeping the best model so far.")

    # Final evaluation of the best model on the test split (if available)
    results = {
        "config": vars(args),
        "resumed_from_epoch": start_epoch - 1,
        "best_val_dice": best_dice,
        "history": history,
    }

    if not checkpoint_path.exists():
        print("No model was saved, so there is nothing to evaluate.")
    else:
        try:
            test_set = PlantSegDataset(args.data_dir, "test", args.image_size)
        except (RuntimeError, FileNotFoundError) as error:
            print(f"Test split skipped: {error}")
        else:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
            test_loader = DataLoader(test_set, shuffle=False, **loader_args)
            test_metrics = run_epoch(
                model, test_loader, criterion, device, use_amp=use_amp
            )
            results["test"] = test_metrics
            print(
                f"Test | dice {test_metrics['dice']:.4f} "
                f"iou {test_metrics['iou']:.4f}"
            )

    with open(output_dir / "results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print(f"Done. Model and results saved in {output_dir}/")


if __name__ == "__main__":
    main()
