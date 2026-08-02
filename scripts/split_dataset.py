"""
Split labeled images into train/val by video prefix (avoid leakage).

Expects flat folders before split:
    dataset/images/all/*.jpg
    dataset/labels/all/*.txt   (same stem as image)

Or Roboflow export layout:
    dataset/images/train, dataset/labels/train, ...

Usage:
    python scripts/split_dataset.py --source dataset/frames_to_label --labels dataset/labels/all --val-ratio 0.2
    python scripts/split_dataset.py --from-flat --images dataset/images/all --labels dataset/labels/all
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Split YOLO dataset into train/val by video.")
    p.add_argument("--images", type=Path, default=root / "dataset" / "images" / "all")
    p.add_argument("--labels", type=Path, default=root / "dataset" / "labels" / "all")
    p.add_argument("--dest", type=Path, default=root / "dataset")
    p.add_argument("--val-ratio", type=float, default=0.2, help="Fraction of videos for val")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--move", action="store_true", help="Move instead of copy")
    p.add_argument("--from-flat", action="store_true", help="Use --images/--labels flat folders")
    return p.parse_args()


def video_prefix(stem: str) -> str:
    """soccer2_f000120 -> soccer2; match_a_001 -> match_a (first two parts if _f present)."""
    if "_f" in stem:
        return stem.split("_f")[0]
    parts = stem.rsplit("_", 1)
    return parts[0] if len(parts) > 1 else stem


def collect_pairs(images_dir: Path, labels_dir: Path) -> list[tuple[Path, Path | None]]:
    pairs: list[tuple[Path, Path | None]] = []
    for img in sorted(images_dir.glob("*")):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        lbl = labels_dir / f"{img.stem}.txt"
        pairs.append((img, lbl if lbl.is_file() else None))
    return pairs


def transfer(src: Path, dst: Path, move: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if move:
        shutil.move(str(src), str(dst))
    else:
        shutil.copy2(src, dst)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    if not args.from_flat:
        raise SystemExit("Use --from-flat with --images and --labels pointing to your flat folders.")

    pairs = collect_pairs(args.images, args.labels)
    if not pairs:
        raise RuntimeError(f"No images in {args.images}")

    by_video: dict[str, list[tuple[Path, Path | None]]] = defaultdict(list)
    for img, lbl in pairs:
        by_video[video_prefix(img.stem)].append((img, lbl))

    videos = sorted(by_video.keys())
    random.shuffle(videos)
    n_val = max(1, int(len(videos) * args.val_ratio))
    val_videos = set(videos[:n_val])
    train_videos = set(videos[n_val:])

    if not train_videos:
        train_videos = val_videos
        val_videos = set()

    stats = {"train": 0, "val": 0, "missing_labels": 0}

    for split, vids in [("train", train_videos), ("val", val_videos)]:
        for vid in sorted(vids):
            for img, lbl in by_video[vid]:
                img_dst = args.dest / "images" / split / img.name
                transfer(img, img_dst, args.move)
                stats[split] += 1
                if lbl is None:
                    stats["missing_labels"] += 1
                    continue
                lbl_dst = args.dest / "labels" / split / lbl.name
                transfer(lbl, lbl_dst, args.move)

    print(f"Videos: train={len(train_videos)} val={len(val_videos)}")
    print(f"Images: train={stats['train']} val={stats['val']}")
    if stats["missing_labels"]:
        print(f"WARNING: {stats['missing_labels']} images have no label file.")


if __name__ == "__main__":
    main()
