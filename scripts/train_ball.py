"""
Train YOLO11 soccer ball detector (fine-tune from pretrained weights).

Usage:
    python scripts/validate_dataset.py --split train
    python scripts/train_ball.py --device 0
    python scripts/train_ball.py --model yolo11s.pt --epochs 100 --batch 16

After training, run inference:
    python detect.py --model runs/ball/soccer_v1/weights/best.pt --ball-class 0 --conf-ball 0.2 ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Fine-tune YOLO for soccer ball detection.")
    p.add_argument("--data", type=Path, default=root / "configs" / "soccer_ball.yaml")
    p.add_argument("--model", type=str, default="yolo11m.pt", help="Base checkpoint")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch", type=int, default=8, help="Batch size; reduce if OOM")
    p.add_argument("--imgsz", type=int, default=1280, help="Match detect.py inference size")
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--project", type=str, default="runs/ball")
    p.add_argument("--name", type=str, default="soccer_v1")
    p.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", action="store_true", help="Resume last run")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset config not found: {args.data}")

    root = Path(__file__).resolve().parent.parent
    train_img = root / "dataset" / "images" / "train"
    val_img = root / "dataset" / "images" / "val"
    n_train = len(list(train_img.glob("*.*"))) if train_img.is_dir() else 0
    n_val = len(list(val_img.glob("*.*"))) if val_img.is_dir() else 0
    if n_train < 50:
        raise RuntimeError(
            f"Too few training images ({n_train}). Need at least ~50; recommend 300+.\n"
            "See docs/YOLO_FINETUNE.md for labeling workflow."
        )
    if n_val < 5:
        print(f"WARNING: only {n_val} val images — split more videos into val.")

    print(f"Data   : {args.data}")
    print(f"Train  : {n_train} images | Val: {n_val} images")
    print(f"Model  : {args.model} -> {args.project}/{args.name}")
    print(f"imgsz={args.imgsz} epochs={args.epochs} batch={args.batch} device={args.device}")

    model = YOLO(args.model)
    results = model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=args.patience,
        workers=args.workers,
        resume=args.resume,
        # Small-object friendly augments
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.0,
        close_mosaic=10,
    )

    best = Path(args.project) / args.name / "weights" / "best.pt"
    print("\nTraining finished.")
    print(f"Best weights: {best.resolve()}")
    print("\nTest on video:")
    print(
        f'  python detect.py --model "{best}" --ball-class 0 --conf-ball 0.15 '
        f'--input input/soccer2.mp4 --output output/soccer2_tracked.mp4 --device {args.device}'
    )
    return results


if __name__ == "__main__":
    main()
