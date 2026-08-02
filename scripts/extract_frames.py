"""
Extract frames from videos for manual annotation.

Usage:
    python scripts/extract_frames.py --input dataset/raw_videos --output dataset/frames_to_label
    python scripts/extract_frames.py --input input/soccer2.mp4 --interval 5 --max-frames 400
"""

from __future__ import annotations

import argparse
import cv2
from pathlib import Path


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Extract frames from soccer videos for labeling.")
    p.add_argument("--input", type=Path, required=True, help="Video file or directory")
    p.add_argument("--output", type=Path, default=root / "dataset" / "frames_to_label")
    p.add_argument("--interval", type=int, default=5, help="Save every N frames (default: 5)")
    p.add_argument(
        "--interval-seconds",
        type=float,
        default=0,
        help="Save one frame every N seconds (overrides --interval when > 0)",
    )
    p.add_argument("--max-frames", type=int, default=0, help="Max frames per video; 0=all")
    p.add_argument("--jpg-quality", type=int, default=95)
    return p.parse_args()


def extract_from_video(
    video: Path,
    out_dir: Path,
    interval: int,
    interval_seconds: float,
    max_frames: int,
    jpg_quality: int,
) -> int:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"  SKIP (cannot open): {video.name}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video.stem
    saved = 0

    if interval_seconds > 0:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / fps if fps > 0 else 0
        second = 0.0
        while second < duration_sec:
            cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000.0)
            ok, frame = cap.read()
            if not ok:
                break
            name = f"{stem}_t{int(second):04d}s.jpg"
            path = out_dir / name
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
            saved += 1
            if max_frames > 0 and saved >= max_frames:
                break
            second += interval_seconds
    else:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % interval == 0:
                name = f"{stem}_f{frame_idx:06d}.jpg"
                path = out_dir / name
                cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
                saved += 1
                if max_frames > 0 and saved >= max_frames:
                    break
            frame_idx += 1

    cap.release()
    print(f"  {video.name}: {saved} frames -> {out_dir.name}/")
    return saved


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.input.is_file():
        videos = [args.input]
    elif args.input.is_dir():
        videos = sorted(
            p for p in args.input.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
        )
    else:
        raise FileNotFoundError(f"Input not found: {args.input}")

    if not videos:
        raise RuntimeError(f"No videos in {args.input}")

    total = 0
    if args.interval_seconds > 0:
        print(f"Extracting to {args.output} (every {args.interval_seconds:g} second(s))...")
    else:
        print(f"Extracting to {args.output} (every {args.interval} frames)...")
    for video in videos:
        total += extract_from_video(
            video,
            args.output,
            args.interval,
            args.interval_seconds,
            args.max_frames,
            args.jpg_quality,
        )
    print(f"Done. {total} frames total.")


if __name__ == "__main__":
    main()
