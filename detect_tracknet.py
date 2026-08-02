"""
Soccer ball tracking with TrackNetV3 (heatmap + InpaintNet trajectory rectification).

Pretrained weights target shuttlecock/badminton; for best soccer results, fine-tune on
labeled soccer clips (see tracknetv3/README.md).

Usage:
    python detect_tracknet.py --input input/soccer2.mp4 --output output/soccer2_tracknet.mp4
    python detect_tracknet.py --device 0 --batch-size 8 --traj-len 12
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from detect import BALL_COLOR, MIN_DRAW_SIZE, TRACK_BOX_THICKNESS, draw_track_box, expand_box_for_draw, open_video_writer
from tracknet_runner import TRACKNET_ROOT, run_tracknet_inference


def estimate_grass_roi(video_path: Path, sample_count: int = 40) -> tuple[int, int, int, int]:
    """Estimate playable grass region; reject detections on buildings/sky."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0, 0, 0, 0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or sample_count
    step = max(1, total // sample_count)
    masks: list[np.ndarray] = []

    for idx in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (32, 35, 35), (92, 255, 255))
        masks.append(green)
    cap.release()

    if not masks:
        return 0, int(height * 0.28), width, height

    grass = np.median(np.stack(masks), axis=0).astype(np.uint8)
    _, grass = cv2.threshold(grass, 100, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, kernel)
    grass = cv2.morphologyEx(grass, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(grass, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, int(height * 0.28), width, height

    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    pad_x, pad_y = int(width * 0.02), int(height * 0.02)
    x1 = max(0, x - pad_x)
    y1 = max(0, y + int(h * 0.05))  # drop fence / background strip above grass
    x2 = min(width, x + w + pad_x)
    y2 = height
    return x1, y1, x2, y2


def _cluster_static_anchors(
    xs: np.ndarray,
    ys: np.ndarray,
    vis: np.ndarray,
    cluster_radius: float,
    min_hits: int,
    max_disp: float,
) -> set[int]:
    """Return indices of points belonging to static false-positive clusters."""
    visible_idx = [i for i, v in enumerate(vis) if v and xs[i] > 0 and ys[i] > 0]
    if len(visible_idx) < min_hits:
        return set()

    remove: set[int] = set()
    used: set[int] = set()
    for seed in visible_idx:
        if seed in used:
            continue
        cluster = [seed]
        for j in visible_idx:
            if j == seed or j in used:
                continue
            dist = ((xs[j] - xs[seed]) ** 2 + (ys[j] - ys[seed]) ** 2) ** 0.5
            if dist <= cluster_radius:
                cluster.append(j)
        if len(cluster) < min_hits:
            continue
        cx = float(np.mean([xs[k] for k in cluster]))
        cy = float(np.mean([ys[k] for k in cluster]))
        disp = max(((xs[k] - cx) ** 2 + (ys[k] - cy) ** 2) ** 0.5 for k in cluster)
        if disp <= max_disp:
            remove.update(cluster)
            used.update(cluster)
    return remove


def filter_tracknet_trajectory(
    pred_dict: dict,
    frame_w: int,
    frame_h: int,
    roi: tuple[int, int, int, int] | None,
    static_cluster_radius: float,
    static_min_hits: int,
    static_max_disp: float,
) -> tuple[dict, dict[str, int]]:
    """Remove background static anchors and off-field detections."""
    frames = np.array(pred_dict["Frame"], dtype=int)
    xs = np.array(pred_dict["X"], dtype=float)
    ys = np.array(pred_dict["Y"], dtype=float)
    vis = np.array(pred_dict["Visibility"], dtype=int)

    stats = {"removed_roi": 0, "removed_static": 0}
    if roi is not None:
        x1, y1, x2, y2 = roi
        for i in range(len(vis)):
            if not vis[i]:
                continue
            if not (x1 <= xs[i] <= x2 and y1 <= ys[i] <= y2):
                vis[i] = 0
                stats["removed_roi"] += 1

    static_idx = _cluster_static_anchors(xs, ys, vis, static_cluster_radius, static_min_hits, static_max_disp)
    for i in static_idx:
        if vis[i]:
            vis[i] = 0
            stats["removed_static"] += 1

    out = {
        **pred_dict,
        "Frame": frames.tolist(),
        "X": xs.astype(int).tolist(),
        "Y": ys.astype(int).tolist(),
        "Visibility": vis.astype(int).tolist(),
    }
    return out, stats


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    default_tracknet = TRACKNET_ROOT / "ckpts" / "TrackNet_best.pt"
    default_inpaint = TRACKNET_ROOT / "ckpts" / "InpaintNet_best.pt"
    parser = argparse.ArgumentParser(description="TrackNetV3 ball tracking for soccer video.")
    parser.add_argument("--input", type=Path, default=root / "input" / "soccer2.mp4")
    parser.add_argument("--output", type=Path, default=root / "output" / "soccer2_tracknet.mp4")
    parser.add_argument("--tracknet-weights", type=Path, default=default_tracknet)
    parser.add_argument("--inpaint-weights", type=Path, default=default_inpaint)
    parser.add_argument("--no-inpaint", action="store_true", help="Skip InpaintNet rectification")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--eval-mode",
        type=str,
        default="weight",
        choices=["nonoverlap", "average", "weight"],
        help="Temporal ensemble mode (default: weight)",
    )
    parser.add_argument("--large-video", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-sample-num", type=int, default=1800)
    parser.add_argument("--traj-len", type=int, default=8, help="Trajectory trail length")
    parser.add_argument("--box-size", type=int, default=MIN_DRAW_SIZE, help="Ball box side in pixels")
    parser.add_argument("--save-csv", type=Path, default=None, help="Optional trajectory CSV path")
    parser.add_argument("--no-field-roi", action="store_true", help="Disable grass ROI filter")
    parser.add_argument("--static-cluster-radius", type=float, default=55.0, help="Static FP cluster radius px")
    parser.add_argument("--static-min-hits", type=int, default=20, help="Min frames to treat cluster as static FP")
    parser.add_argument("--static-max-disp", type=float, default=15.0, help="Max displacement px for static cluster")
    return parser.parse_args()


def pred_dict_to_frame_map(pred_dict: dict) -> dict[int, tuple[int, int, int]]:
    """Map frame index -> (x, y, visibility)."""
    out: dict[int, tuple[int, int, int]] = {}
    for f, x, y, v in zip(pred_dict["Frame"], pred_dict["X"], pred_dict["Y"], pred_dict["Visibility"]):
        out[int(f)] = (int(x), int(y), int(v))
    return out


def write_trajectory_video(
    video_path: Path,
    output_path: Path,
    pred_dict: dict,
    traj_len: int,
    box_size: int,
) -> tuple[int, int]:
    frame_map = pred_dict_to_frame_map(pred_dict)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f"{output_path.stem}.part{output_path.suffix}")
    writer = open_video_writer(temp_path, fps, width, height)

    traj: deque[tuple[int, int] | None] = deque(maxlen=traj_len)
    visible_total = 0
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            x, y, vis = frame_map.get(frame_idx, (0, 0, 0))
            if vis:
                visible_total += 1
                traj.appendleft((x, y))
                half = box_size // 2
                x1, y1, x2, y2 = expand_box_for_draw(x - half, y - half, x + half, y + half, box_size)
                draw_track_box(frame, x1, y1, x2, y2, "Ball TrackNet", BALL_COLOR, TRACK_BOX_THICKNESS)
            else:
                traj.appendleft(None)

            for i, pt in enumerate(traj):
                if pt is None:
                    continue
                px, py = pt
                alpha = max(40, 200 - i * 20)
                cv2.circle(frame, (px, py), 3, (0, alpha, 255), -1, lineType=cv2.LINE_AA)

            writer.write(frame)
            frame_idx += 1
            if frame_count > 0 and frame_idx % 30 == 0:
                print(f"  {frame_idx}/{frame_count} frames ({100.0 * frame_idx / frame_count:.1f}%)")
    finally:
        cap.release()
        writer.release()

    if output_path.exists():
        output_path.unlink()
    temp_path.replace(output_path)
    return frame_idx, visible_total


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Input video not found: {args.input}")
    if not args.tracknet_weights.is_file():
        raise FileNotFoundError(
            f"TrackNet weights not found: {args.tracknet_weights}\n"
            "Download from tracknetv3 README (Google Drive) into tracknetv3/ckpts/"
        )

    inpaint = None if args.no_inpaint else args.inpaint_weights
    if inpaint is not None and not inpaint.is_file():
        print(f"WARNING: InpaintNet weights missing ({inpaint}), running TrackNet only.")
        inpaint = None

    if args.device != "cpu" and torch.cuda.is_available():
        print(f"GPU   : {torch.cuda.get_device_name(int(args.device) if args.device.isdigit() else 0)}")
    else:
        print("GPU   : not used (CPU inference)")

    print(f"Input : {args.input}")
    print(f"Output: {args.output}")
    print(f"Model : TrackNetV3 ({'TrackNet + InpaintNet' if inpaint else 'TrackNet only'})")
    print("Phase 1/2: Running neural inference (may take a few minutes)...")

    pred_dict = run_tracknet_inference(
        args.input,
        args.tracknet_weights,
        inpaint,
        device=args.device,
        batch_size=args.batch_size,
        eval_mode=args.eval_mode,
        large_video=args.large_video,
        max_sample_num=args.max_sample_num,
    )

    cap = cv2.VideoCapture(str(args.input))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    roi = None if args.no_field_roi else estimate_grass_roi(args.input)
    if roi is not None:
        print(f"Filter: grass ROI x=[{roi[0]},{roi[2]}] y=[{roi[1]},{roi[3]}]")
    pred_dict, fstats = filter_tracknet_trajectory(
        pred_dict,
        frame_w,
        frame_h,
        roi,
        args.static_cluster_radius,
        args.static_min_hits,
        args.static_max_disp,
    )
    print(f"Filter: removed_roi={fstats['removed_roi']}, removed_static={fstats['removed_static']}")

    if args.save_csv:
        args.save_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "Frame": pred_dict["Frame"],
                "X": pred_dict["X"],
                "Y": pred_dict["Y"],
                "Visibility": pred_dict["Visibility"],
            }
        ).to_csv(args.save_csv, index=False)
        print(f"CSV   : {args.save_csv}")

    print("Phase 2/2: Rendering output video...")
    frames, visible = write_trajectory_video(
        args.input, args.output, pred_dict, args.traj_len, args.box_size
    )
    print(f"Done. Saved to: {args.output} ({frames} frames)")
    print(f"Stats : visible_frames={visible}/{frames} ({100.0 * visible / max(frames, 1):.1f}%)")


if __name__ == "__main__":
    main()
