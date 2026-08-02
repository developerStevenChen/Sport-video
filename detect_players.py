"""
Detect and track all athletes (YOLO person class) in soccer video.

Usage:
    python detect_players.py --input input/10s.mp4 --output output/10s_players.mp4
    python detect_players.py --tracker botsort --input input/10s.mp4 --output output/10s_players_botsort.mp4
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml
from ultralytics.utils.torch_utils import select_device

PERSON_CLASS = 0
PLAYER_COLOR = (0, 200, 0)  # BGR green

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.55
FONT_THICKNESS = 2
BOX_THICKNESS = 2


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Detect and track all players in soccer video.")
    p.add_argument("--input", type=Path, default=root / "input" / "soccer.mp4")
    p.add_argument("--output", type=Path, default=root / "output" / "players_tracked.mp4")
    p.add_argument("--model", type=str, default="yolo11m.pt", help="COCO pretrained YOLO (person=class 0)")
    p.add_argument("--conf", type=float, default=0.45, help="Person detection confidence (default: 0.45)")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--half", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--tracker",
        type=str,
        default="bytetrack",
        choices=["bytetrack", "botsort"],
        help="Tracker backend: bytetrack or botsort (ReID-ready, default: bytetrack)",
    )
    p.add_argument(
        "--detect-interval",
        type=int,
        default=1,
        help="Run YOLO every N frames (bytetrack only; botsort always tracks every frame)",
    )
    p.add_argument(
        "--min-hits",
        type=int,
        default=3,
        help="Show track after N matched detections (default: 3, filters one-frame ghosts)",
    )
    p.add_argument(
        "--filter-static",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Hide tracks that barely move (fence posts / grass glitches) (default: on)",
    )
    p.add_argument(
        "--static-min-px",
        type=float,
        default=15.0,
        help="Min pixel movement over 20 frames when --filter-static (default: 15)",
    )
    p.add_argument(
        "--include-lost",
        action="store_true",
        help="Draw ByteTrack lost tracks (more ghost boxes; default: off)",
    )
    return p.parse_args()


def setup_cuda(device_str: str) -> torch.device:
    device = select_device(device_str, verbose=False)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(device.index or 0)
        vram_gb = torch.cuda.get_device_properties(device.index or 0).total_memory / (1024**3)
        print(f"GPU   : {gpu_name} ({vram_gb:.1f} GB VRAM)")
    else:
        print("GPU   : not available — running on CPU")
    return device


def open_video_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create output video: {path}")
    return writer


def make_tracker(conf: float) -> BYTETracker:
    cfg_path = check_yaml("bytetrack.yaml")
    args = YAML.load(cfg_path)
    args["track_high_thresh"] = max(conf, 0.03)
    args["new_track_thresh"] = max(conf, 0.03)
    args["track_low_thresh"] = max(conf * 0.5, 0.01)
    args["track_buffer"] = 60
    args["match_thresh"] = 0.75
    return BYTETracker(IterableSimpleNamespace(**args))


def empty_boxes(orig_shape: tuple[int, int]) -> Boxes:
    return Boxes(torch.zeros((0, 6), dtype=torch.float32), orig_shape)


def result_to_boxes(result, orig_shape: tuple[int, int]) -> Boxes:
    if result.boxes is None or len(result.boxes) == 0:
        return empty_boxes(orig_shape)
    b = result.boxes
    data = torch.cat([b.xyxy, b.conf.view(-1, 1), b.cls.view(-1, 1)], dim=1)
    return Boxes(data, orig_shape)


def boxes_for_tracker(boxes: Boxes) -> np.ndarray:
    return boxes.cpu().numpy()


def filter_person_boxes(result, frame_w: int, frame_h: int, min_conf: float):
    """Drop non person-shaped boxes (grass patches, fence posts, crowd blobs)."""
    if result.boxes is None or len(result.boxes) == 0:
        return result

    frame_area = frame_w * frame_h
    min_h = max(28, int(frame_h * 0.04))
    keep = []
    for i, box in enumerate(result.boxes):
        conf = float(box.conf[0])
        if conf < min_conf:
            continue
        x1, y1, x2, y2 = map(float, box.xyxy[0])
        w, h = x2 - x1, y2 - y1
        if h < min_h or w < 8:
            continue
        aspect = h / w if w > 0 else 0.0
        if aspect < 1.15 or aspect > 5.5:
            continue
        area = w * h
        if area < 400 or area > frame_area * 0.12:
            continue
        keep.append(i)

    if not keep:
        result.boxes = None
        return result

    idx = torch.tensor(keep, dtype=torch.long)
    result.boxes = result.boxes[idx]
    return result


def collect_tracks(tracker: BYTETracker, include_lost: bool) -> np.ndarray:
    rows = []
    sources = list(tracker.tracked_stracks)
    if include_lost:
        sources += list(tracker.lost_stracks)
    for track in sources:
        if track.is_activated:
            rows.append(track.result)
    if not rows:
        return np.empty((0, 8), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


class MotionFilter:
    """Remove static false tracks (fence posts, fixed grass highlights)."""

    def __init__(self, window: int = 20, min_disp: float = 15.0) -> None:
        self.window = window
        self.min_disp = min_disp
        self.history: dict[int, deque[tuple[float, float]]] = {}

    def update(self, track_id: int, cx: float, cy: float) -> bool:
        if self.min_disp <= 0:
            return True
        pts = self.history.setdefault(track_id, deque(maxlen=self.window))
        pts.append((cx, cy))
        if len(pts) < max(4, self.window // 2):
            return True
        x0, y0 = pts[0]
        x1, y1 = pts[-1]
        disp = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        return disp >= self.min_disp

    def prune(self, active_ids: set[int]) -> None:
        for tid in list(self.history):
            if tid not in active_ids:
                del self.history[tid]


class HitCounter:
    def __init__(self, min_hits: int) -> None:
        self.min_hits = min_hits
        self.hits: dict[int, int] = {}

    def register(self, track_ids: set[int]) -> None:
        for tid in track_ids:
            self.hits[tid] = self.hits.get(tid, 0) + 1

    def visible(self, track_id: int) -> bool:
        return self.hits.get(track_id, 0) >= self.min_hits

    def prune(self, active_ids: set[int]) -> None:
        for tid in list(self.hits):
            if tid not in active_ids:
                del self.hits[tid]


def person_box_ok(x1: float, y1: float, x2: float, y2: float, frame_w: int, frame_h: int) -> bool:
    w, h = x2 - x1, y2 - y1
    if h < max(28, int(frame_h * 0.04)) or w < 8:
        return False
    aspect = h / w if w > 0 else 0.0
    if aspect < 1.15 or aspect > 5.5:
        return False
    area = w * h
    frame_area = frame_w * frame_h
    return 400 <= area <= frame_area * 0.12


def draw_player_box(frame, x1: int, y1: int, x2: int, y2: int, label: str) -> None:
    cv2.rectangle(frame, (x1, y1), (x2, y2), PLAYER_COLOR, BOX_THICKNESS)
    (tw, th), base = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)
    top = max(y1 - th - base - 6, 0)
    cv2.rectangle(frame, (x1, top), (x1 + tw + 8, top + th + base + 6), PLAYER_COLOR, -1)
    cv2.putText(frame, label, (x1 + 4, top + th + 2), FONT, FONT_SCALE, (0, 0, 0), FONT_THICKNESS, cv2.LINE_AA)


def draw_all_players(
    frame,
    tracks: np.ndarray,
    hit_counter: HitCounter,
    motion_filter: MotionFilter | None,
) -> int:
    if tracks is None or len(tracks) == 0:
        return 0

    active_ids: set[int] = set()
    drawn = 0
    for row in tracks:
        x1, y1, x2, y2 = map(int, row[:4])
        track_id = int(row[4])
        score = float(row[5])
        cls_id = int(row[6])
        if cls_id != PERSON_CLASS:
            continue
        active_ids.add(track_id)
        if not hit_counter.visible(track_id):
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if motion_filter is not None and not motion_filter.update(track_id, cx, cy):
            continue
        draw_player_box(frame, x1, y1, x2, y2, f"Player #{track_id} {score:.2f}")
        drawn += 1

    hit_counter.prune(active_ids)
    if motion_filter is not None:
        motion_filter.prune(active_ids)
    return drawn


def draw_botsort_result(
    frame,
    result,
    hit_counter: HitCounter,
    motion_filter: MotionFilter | None,
    frame_w: int,
    frame_h: int,
) -> int:
    if result.boxes is None or len(result.boxes) == 0 or result.boxes.id is None:
        return 0

    active_ids: set[int] = set()
    candidates: list[tuple[int, float, float, float, float, float]] = []
    for box, track_id_t in zip(result.boxes, result.boxes.id):
        track_id = int(track_id_t)
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        if cls_id != PERSON_CLASS:
            continue
        x1, y1, x2, y2 = map(float, box.xyxy[0])
        if not person_box_ok(x1, y1, x2, y2, frame_w, frame_h):
            continue
        candidates.append((track_id, conf, x1, y1, x2, y2))

    if candidates:
        hit_counter.register({c[0] for c in candidates})

    drawn = 0
    for track_id, conf, x1, y1, x2, y2 in candidates:
        active_ids.add(track_id)
        if not hit_counter.visible(track_id):
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if motion_filter is not None and not motion_filter.update(track_id, cx, cy):
            continue
        draw_player_box(frame, int(x1), int(y1), int(x2), int(y2), f"Player #{track_id} {conf:.2f}")
        drawn += 1

    hit_counter.prune(active_ids)
    if motion_filter is not None:
        motion_filter.prune(active_ids)
    return drawn


def load_model(model_name: str, device: torch.device, imgsz: int, use_half: bool) -> YOLO:
    print(f"Loading model: {model_name}")
    model = YOLO(model_name)
    warmup = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    model.predict(warmup, classes=[PERSON_CLASS], imgsz=imgsz, device=device, half=use_half, verbose=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"Model : ready on {device}" + (" (FP16)" if use_half and device.type == "cuda" else ""))
    return model


def detect_persons(model, frame, conf, imgsz, device, use_half):
    return model.predict(
        frame,
        classes=[PERSON_CLASS],
        conf=conf,
        imgsz=imgsz,
        device=device,
        half=use_half,
        verbose=False,
    )[0]


def track_persons_botsort(model, frame, conf, imgsz, device, use_half, tracker_yaml: str):
    return model.track(
        frame,
        persist=True,
        tracker=tracker_yaml,
        classes=[PERSON_CLASS],
        conf=conf,
        imgsz=imgsz,
        device=device,
        half=use_half,
        verbose=False,
    )[0]


def process_video_botsort(
    input_path: Path,
    output_path: Path,
    model_name: str,
    conf: float,
    imgsz: int,
    device_str: str,
    use_half: bool,
    min_hits: int,
    filter_static: bool,
    static_min_px: float,
) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    device = setup_cuda(device_str)
    use_half = use_half and device.type == "cuda"
    tracker_yaml = check_yaml("botsort.yaml")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f"{output_path.stem}.part{output_path.suffix}")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = open_video_writer(temp_path, fps, width, height)
    model = load_model(model_name, device, imgsz, use_half)
    hit_counter = HitCounter(min_hits)
    motion_filter = MotionFilter(min_disp=static_min_px) if filter_static else None

    print(f"Input : {input_path}")
    print(f"Output: {output_path}")
    print(f"Video : {width}x{height} @ {fps:.2f} FPS, {frame_count} frames")
    print(f"Mode  : BoT-SORT | person class {PERSON_CLASS} | every frame")
    print(f"Conf  : {conf:.2f} | imgsz={imgsz} | min_hits={min_hits}")
    print(f"Tracker config: {tracker_yaml}")
    if filter_static:
        print(f"Filter: person-shape + static>{static_min_px:.0f}px/20f")
    print("Processing...")

    frame_idx = 0
    max_players = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            result = track_persons_botsort(model, frame, conf, imgsz, device, use_half, tracker_yaml)
            drawn = draw_botsort_result(frame, result, hit_counter, motion_filter, width, height)
            max_players = max(max_players, drawn)
            writer.write(frame)

            frame_idx += 1
            if frame_count > 0 and frame_idx % 60 == 0:
                pct = 100.0 * frame_idx / frame_count
                print(f"  {frame_idx}/{frame_count} frames ({pct:.1f}%)")

    finally:
        cap.release()
        writer.release()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if frame_count > 0 and frame_idx != frame_count:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Incomplete encode: {frame_idx}/{frame_count} frames.")

    if output_path.exists():
        output_path.unlink()
    temp_path.replace(output_path)
    print(f"Done. Saved to: {output_path} ({frame_idx} frames)")
    print(f"Stats : max players in one frame={max_players}")


def process_video_bytetrack(
    input_path: Path,
    output_path: Path,
    model_name: str,
    conf: float,
    imgsz: int,
    device_str: str,
    use_half: bool,
    detect_interval: int,
    min_hits: int,
    filter_static: bool,
    static_min_px: float,
    include_lost: bool,
) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    device = setup_cuda(device_str)
    use_half = use_half and device.type == "cuda"
    detect_interval = max(1, detect_interval)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f"{output_path.stem}.part{output_path.suffix}")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_shape = (height, width)

    writer = open_video_writer(temp_path, fps, width, height)
    model = load_model(model_name, device, imgsz, use_half)
    tracker = make_tracker(conf)
    hit_counter = HitCounter(min_hits)
    motion_filter = MotionFilter(min_disp=static_min_px) if filter_static else None

    print(f"Input : {input_path}")
    print(f"Output: {output_path}")
    print(f"Video : {width}x{height} @ {fps:.2f} FPS, {frame_count} frames")
    print(f"Mode  : ByteTrack | person class {PERSON_CLASS} | YOLO every {detect_interval} frame(s)")
    print(f"Conf  : {conf:.2f} | imgsz={imgsz} | min_hits={min_hits}")
    if filter_static:
        print(f"Filter: person-shape + static>{static_min_px:.0f}px/20f")
    print("Processing...")

    frame_idx = 0
    det_frames = 0
    max_players = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            run_yolo = frame_idx % detect_interval == 0
            if run_yolo:
                result = detect_persons(model, frame, conf, imgsz, device, use_half)
                result = filter_person_boxes(result, width, height, conf)
                tracker.update(boxes_for_tracker(result_to_boxes(result, orig_shape)), frame)
                det_frames += 1
            else:
                tracker.update(boxes_for_tracker(empty_boxes(orig_shape)), frame)

            tracks = collect_tracks(tracker, include_lost)
            if len(tracks):
                hit_counter.register({int(t[4]) for t in tracks})

            drawn = draw_all_players(frame, tracks, hit_counter, motion_filter)
            max_players = max(max_players, drawn)
            writer.write(frame)

            frame_idx += 1
            if frame_count > 0 and frame_idx % 60 == 0:
                pct = 100.0 * frame_idx / frame_count
                print(f"  {frame_idx}/{frame_count} frames ({pct:.1f}%)")

    finally:
        cap.release()
        writer.release()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if frame_count > 0 and frame_idx != frame_count:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Incomplete encode: {frame_idx}/{frame_count} frames.")

    if output_path.exists():
        output_path.unlink()
    temp_path.replace(output_path)
    print(f"Done. Saved to: {output_path} ({frame_idx} frames)")
    print(f"Stats : YOLO frames={det_frames}, max players in one frame={max_players}")


def main() -> None:
    args = parse_args()
    if args.tracker == "botsort":
        process_video_botsort(
            args.input,
            args.output,
            args.model,
            args.conf,
            args.imgsz,
            args.device,
            args.half,
            args.min_hits,
            args.filter_static,
            args.static_min_px,
        )
    else:
        process_video_bytetrack(
            args.input,
            args.output,
            args.model,
            args.conf,
            args.imgsz,
            args.device,
            args.half,
            args.detect_interval,
            args.min_hits,
            args.filter_static,
            args.static_min_px,
            args.include_lost,
        )


if __name__ == "__main__":
    main()
