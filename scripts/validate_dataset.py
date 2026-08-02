"""
Validate YOLO label format and visualize random samples.

Usage:
    python scripts/validate_dataset.py
    python scripts/validate_dataset.py --split val --preview 12
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Validate soccer ball YOLO dataset.")
    p.add_argument("--dataset", type=Path, default=root / "dataset")
    p.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    p.add_argument("--preview", type=int, default=0, help="Save N preview images with boxes")
    p.add_argument("--preview-dir", type=Path, default=root / "dataset" / "preview")
    return p.parse_args()


def parse_label_line(line: str) -> tuple[int, float, float, float, float] | None:
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    cls = int(parts[0])
    coords = tuple(float(x) for x in parts[1:])
    if not all(0 <= c <= 1 for c in coords):
        return None
    cx, cy, w, h = coords
    if w <= 0 or h <= 0:
        return None
    if cx - w / 2 < 0 or cx + w / 2 > 1 or cy - h / 2 < 0 or cy + h / 2 > 1:
        return None
    return cls, cx, cy, w, h


def yolo_to_xyxy(cx: float, cy: float, w: float, h: float, iw: int, ih: int) -> tuple[int, int, int, int]:
    x1 = int((cx - w / 2) * iw)
    y1 = int((cy - h / 2) * ih)
    x2 = int((cx + w / 2) * iw)
    y2 = int((cy + h / 2) * ih)
    return x1, y1, x2, y2


def main() -> None:
    args = parse_args()
    img_dir = args.dataset / "images" / args.split
    lbl_dir = args.dataset / "labels" / args.split

    images = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise RuntimeError(f"No images in {img_dir}")

    errors: list[str] = []
    empty_labels = 0
    total_boxes = 0
    class_ids: set[int] = set()

    for img_path in images:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            errors.append(f"Missing label: {lbl_path.name}")
            continue
        text = lbl_path.read_text(encoding="utf-8").strip()
        if not text:
            empty_labels += 1
            continue
        for li, line in enumerate(text.splitlines(), 1):
            parsed = parse_label_line(line)
            if parsed is None:
                errors.append(f"Bad line {lbl_path.name}:{li} -> {line!r}")
                continue
            cls, cx, cy, w, h = parsed
            class_ids.add(cls)
            total_boxes += 1
            if w * img_path.stat().st_size > 0.5:  # rough; real check needs image size
                pass

    # size check on sample
    big_boxes = 0
    tiny_boxes = 0
    for img_path in images[: min(50, len(images))]:
        img = cv2.imread(str(img_path))
        if img is None:
            errors.append(f"Unreadable image: {img_path.name}")
            continue
        ih, iw = img.shape[:2]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parsed = parse_label_line(line)
            if not parsed:
                continue
            _, cx, cy, w, h = parsed
            bw, bh = w * iw, h * ih
            if bw > iw * 0.15 or bh > ih * 0.15:
                big_boxes += 1
            if bw < 4 or bh < 4:
                tiny_boxes += 1

    print(f"Split     : {args.split}")
    print(f"Images    : {len(images)}")
    print(f"Boxes     : {total_boxes}")
    print(f"Empty lbl : {empty_labels} (no ball in frame — OK if intentional)")
    print(f"Classes   : {sorted(class_ids) or 'none'}")
    print(f"Big boxes : {big_boxes} (warn if >0 — box may be too large)")
    print(f"Tiny boxes: {tiny_boxes} (warn if many — check annotation)")
    print(f"Errors    : {len(errors)}")
    for e in errors[:20]:
        print(f"  - {e}")
    if len(errors) > 20:
        print(f"  ... and {len(errors) - 20} more")

    if args.preview > 0:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        sample = random.sample(images, min(args.preview, len(images)))
        for img_path in sample:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            ih, iw = img.shape[:2]
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.is_file():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parsed = parse_label_line(line)
                    if not parsed:
                        continue
                    _, cx, cy, w, h = parsed
                    x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, w, h, iw, ih)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
            out = args.preview_dir / f"{args.split}_{img_path.name}"
            cv2.imwrite(str(out), img)
        print(f"Preview   : {args.preview_dir} ({len(sample)} images)")

    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
