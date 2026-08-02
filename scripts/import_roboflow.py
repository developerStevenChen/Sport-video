"""
Import Roboflow YOLOv8/v11 export zip into project dataset layout.

Roboflow export settings:
    Format: YOLOv11 / YOLOv8
    Split: train / valid / test
    Include: images + labels

Usage:
    python scripts/import_roboflow.py --zip path/to/export.zip
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Import Roboflow YOLO zip into dataset/.")
    p.add_argument("--zip", type=Path, required=True)
    p.add_argument("--dest", type=Path, default=root / "dataset")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def copy_tree(src: Path, dst: Path, overwrite: bool) -> int:
    if not src.is_dir():
        return 0
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in src.iterdir():
        if f.suffix.lower() not in {".jpg", ".jpeg", ".png", ".txt"}:
            continue
        target = dst / f.name
        if target.exists() and not overwrite:
            continue
        shutil.copy2(f, target)
        n += 1
    return n


def find_split(root: Path, split: str) -> tuple[Path | None, Path | None]:
    """Roboflow uses valid/ or val/."""
    aliases = {"val": ["val", "valid"], "train": ["train"], "test": ["test"]}
    for name in aliases.get(split, [split]):
        img = root / name / "images"
        lbl = root / name / "labels"
        if img.is_dir() and lbl.is_dir():
            return img, lbl
        img = root / "images" / name
        lbl = root / "labels" / name
        if img.is_dir() and lbl.is_dir():
            return img, lbl
    return None, None


def main() -> None:
    args = parse_args()
    if not args.zip.is_file():
        raise FileNotFoundError(args.zip)

    tmp = args.dest / "_roboflow_import_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    with zipfile.ZipFile(args.zip, "r") as zf:
        zf.extractall(tmp)

    # zip may contain one top-level folder
    roots = [tmp]
    subdirs = [p for p in tmp.iterdir() if p.is_dir()]
    if len(subdirs) == 1 and not (tmp / "train").exists():
        roots = [subdirs[0]]

    stats = {"train": 0, "val": 0, "test": 0}
    for root in roots:
        for split, dest_name in [("train", "train"), ("val", "val"), ("test", "test")]:
            img_src, lbl_src = find_split(root, split)
            if img_src is None:
                continue
            stats[dest_name] += copy_tree(img_src, args.dest / "images" / dest_name, args.overwrite)
            copy_tree(lbl_src, args.dest / "labels" / dest_name, args.overwrite)

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Imported -> {args.dest}")
    print(f"  train images: {stats['train']}")
    print(f"  val images  : {stats['val']}")
    print(f"  test images : {stats['test']}")
    print("\nNext:")
    print("  python scripts/validate_dataset.py --split train --preview 8")
    print("  python scripts/train_ball.py --device 0")


if __name__ == "__main__":
    main()
