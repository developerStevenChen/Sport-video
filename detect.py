"""
Soccer ball tracking demo — YOLO+Kalman or TrackNetV3.

YOLO mode (default):
    python detect.py --input input/soccer.mp4 --output output/tracked.mp4

TrackNetV3 mode (better for small/fast balls, needs tracknetv3/ckpts):
    python detect_tracknet.py --input input/soccer2.mp4 --output output/soccer2_tracknet.mp4
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML
from ultralytics.utils.torch_utils import select_device
from ultralytics.utils.checks import check_yaml

BALL_CLASS = 32  # COCO sports ball; use --ball-class 0 for fine-tuned single-class model
PERSON_CLASS = 0

BALL_COLOR = (255, 0, 0)    # BGR — blue
PERSON_COLOR = (0, 0, 255)  # BGR — red

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.55
FONT_THICKNESS = 2
BOX_THICKNESS = 2
TRACK_BOX_THICKNESS = 3
MIN_DRAW_SIZE = 16  # minimum box side in pixels so tiny balls stay visible


def open_video_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create output video: {path}")
    return writer


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Sparse YOLO + ByteTrack ball tracking for soccer video.")
    parser.add_argument("--input", type=Path, default=root / "input" / "soccer.mp4")
    parser.add_argument("--output", type=Path, default=root / "output" / "soccer_tracked.mp4")
    parser.add_argument("--model", type=str, default="yolo11m.pt")
    parser.add_argument(
        "--ball-class",
        type=int,
        default=32,
        help="YOLO class id for ball: 32=COCO pretrained, 0=fine-tuned soccer_ball (default: 32)",
    )
    parser.add_argument("--imgsz-ball", type=int, default=1280, help="YOLO input size for ball (default: 1280)")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--half", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--detect-interval", type=int, default=3, help="Run YOLO every N frames;中间帧卡尔曼臆测 (default: 3)")
    parser.add_argument("--conf-ball", type=float, default=0.03, help="Ball detection confidence minimum (default: 0.03)")
    parser.add_argument("--conf-person", type=float, default=0.3, help="Person confidence when --track-person")
    parser.add_argument(
        "--track-person",
        action="store_true",
        help="Also track persons (YOLO every N frames). Off by default for speed.",
    )
    parser.add_argument(
        "--min-track-frames",
        type=int,
        default=1,
        help="Show track only after this many matched detections (default: 1)",
    )
    parser.add_argument(
        "--confirm-hits",
        type=int,
        default=3,
        help="Confirm/re-acquire ball after this many detections in window (default: 3)",
    )
    parser.add_argument(
        "--confirm-window",
        type=int,
        default=9,
        help="Confirmation window in video frames (default: 9)",
    )
    parser.add_argument(
        "--recover-coast",
        type=int,
        default=30,
        help="Keep Kalman predicting this many frames while lost (default: 30)",
    )
    parser.add_argument(
        "--static-filter-px",
        type=float,
        default=0.0,
        help="Hide static tracks moving less than this px over 25 frames; 0=off (default: 0)",
    )
    parser.add_argument(
        "--ball-heuristics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use grass/person-ratio/motion rules to filter ball false positives (default: on)",
    )
    parser.add_argument(
        "--heuristic-min-score",
        type=float,
        default=0.22,
        help="Drop ball candidates below this combined heuristic score (default: 0.22)",
    )
    return parser.parse_args()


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


def make_tracker(conf_ball: float) -> BYTETracker:
    cfg_path = check_yaml("bytetrack.yaml")
    args = YAML.load(cfg_path)
    # Align ByteTrack thresholds with YOLO conf — otherwise sub-0.40 detections never become tracks.
    args["track_high_thresh"] = max(conf_ball, 0.03)
    args["new_track_thresh"] = max(conf_ball, 0.03)
    args["track_low_thresh"] = max(conf_ball * 0.5, 0.01)
    args["track_buffer"] = 45
    args["match_thresh"] = 0.75
    from ultralytics.utils import IterableSimpleNamespace

    return BYTETracker(IterableSimpleNamespace(**args))


def empty_boxes(orig_shape: tuple[int, int]) -> Boxes:
    return Boxes(torch.zeros((0, 6), dtype=torch.float32), orig_shape)


def result_to_boxes(result, orig_shape: tuple[int, int]) -> Boxes:
    if result.boxes is None or len(result.boxes) == 0:
        return empty_boxes(orig_shape)
    b = result.boxes
    data = torch.cat([b.xyxy, b.conf.view(-1, 1), b.cls.view(-1, 1)], dim=1)
    return Boxes(data, orig_shape)


def boxes_for_tracker(boxes: Boxes) -> Boxes:
    """ByteTrack expects CPU-side box tensors."""
    return boxes.cpu().numpy()


def collect_tracker_outputs(tracker: BYTETracker) -> np.ndarray:
    """Return activated tracks including Kalman-predicted lost tracks."""
    rows = []
    for track in tracker.tracked_stracks + tracker.lost_stracks:
        if track.is_activated:
            rows.append(track.result)
    if not rows:
        return np.empty((0, 8), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


@dataclass
class BallScoreContext:
    frame: np.ndarray | None = None
    person_boxes: list[tuple[float, float, float, float]] | None = None
    prev_center: tuple[float, float] | None = None
    recent_points: list[tuple[float, float, int]] | None = None
    use_heuristics: bool = False
    min_score: float = 0.22


def extract_person_boxes(result) -> list[tuple[float, float, float, float]]:
    if result is None or result.boxes is None or len(result.boxes) == 0:
        return []
    boxes: list[tuple[float, float, float, float]] = []
    for box in result.boxes:
        x1, y1, x2, y2 = map(float, box.xyxy[0])
        boxes.append((x1, y1, x2, y2))
    return boxes


def _green_ratio(bgr: np.ndarray) -> float:
    if bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
    return float(np.count_nonzero(mask)) / mask.size


def grass_likeness_score(frame: np.ndarray | None, x1: float, y1: float, x2: float, y2: float) -> float:
    """How much green grass is under/near the detection (0–1)."""
    if frame is None:
        return 0.5
    h, w = frame.shape[:2]
    xi1, yi1 = max(0, int(x1)), max(0, int(y1))
    xi2, yi2 = min(w, int(x2)), min(h, int(y2))
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.5

    bw, bh = xi2 - xi1, yi2 - yi1
    pad_x = max(2, bw // 4)
    sx1, sx2 = max(0, xi1 - pad_x), min(w, xi2 + pad_x)
    sy2 = min(h, yi2 + max(6, bh))
    below = frame[yi2:sy2, sx1:sx2]

    cx1 = max(0, int((x1 + x2) / 2) - max(2, bw // 3))
    cx2 = min(w, int((x1 + x2) / 2) + max(2, bw // 3))
    cy1 = max(0, int((y1 + y2) / 2) - max(2, bh // 3))
    cy2 = min(h, int((y1 + y2) / 2) + max(2, bh // 3))
    center = frame[cy1:cy2, cx1:cx2]

    ratios = [_green_ratio(r) for r in (below, center) if r.size > 0]
    if not ratios:
        return 0.5
    green = max(ratios)
    if green >= 0.45:
        return 1.0
    if green >= 0.20:
        return 0.5 + (green - 0.20) / 0.25 * 0.5
    return green / 0.20 * 0.5


def person_ratio_score(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    person_boxes: list[tuple[float, float, float, float]] | None,
) -> float:
    """Ball should be much smaller than nearby players (0–1)."""
    if not person_boxes:
        return 0.5

    ball_area = max(1.0, (x2 - x1) * (y2 - y1))
    bcx, bcy = (x1 + x2) / 2, (y1 + y2) / 2
    best_area = None
    best_dist = float("inf")
    for px1, py1, px2, py2 in person_boxes:
        pcx, pcy = (px1 + px2) / 2, (py1 + py2) / 2
        dist = ((bcx - pcx) ** 2 + (bcy - pcy) ** 2) ** 0.5
        if dist < best_dist:
            best_dist = dist
            best_area = max(1.0, (px2 - px1) * (py2 - py1))

    if best_area is None:
        return 0.5

    ratio = ball_area / best_area
    if ratio > 0.12:
        return 0.0
    if ratio < 0.00005:
        return 0.35

    ideal = 0.012
    return max(0.0, 1.0 - abs(np.log(ratio + 1e-12) - np.log(ideal)) / 3.5)


def history_speed_score(
    cx: float,
    cy: float,
    recent_points: list[tuple[float, float, int]] | None,
) -> float:
    """Moving balls score higher; static spots (penalty mark) score lower."""
    if not recent_points or len(recent_points) < 2:
        return 0.5

    max_step = 0.0
    for px, py, _ in recent_points[-4:]:
        step = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
        max_step = max(max_step, step)

    if max_step >= 18:
        return 1.0
    if max_step >= 6:
        return 0.55 + (max_step - 6) / 12 * 0.45
    if max_step >= 2:
        return 0.35 + (max_step - 2) / 4 * 0.20
    return 0.25


def ball_likeness_score(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    conf: float,
    frame_w: int,
    frame_h: int,
    ctx: BallScoreContext | None = None,
) -> float:
    """Score how ball-like a detection is (0–1). Higher = more likely the real soccer ball."""
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return 0.0

    area_ratio = (w * h) / (frame_w * frame_h)
    aspect = w / h
    aspect_score = 1.0 - min(abs(aspect - 1.0) / 1.0, 1.0)

    if area_ratio < 0.00002 or area_ratio > 0.004:
        size_score = 0.0
    else:
        ideal = 0.00015
        size_score = max(0.0, 1.0 - abs(np.log(area_ratio + 1e-12) - np.log(ideal)) / 4.0)

    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    motion_score = 0.5
    prev_center = ctx.prev_center if ctx else None
    if prev_center is not None:
        dist = ((cx - prev_center[0]) ** 2 + (cy - prev_center[1]) ** 2) ** 0.5
        max_jump = max(frame_w, frame_h) * 0.12
        motion_score = max(0.0, 1.0 - dist / max_jump)

    if ctx is None or not ctx.use_heuristics:
        return 0.40 * conf + 0.25 * aspect_score + 0.25 * size_score + 0.10 * motion_score

    grass_score = grass_likeness_score(ctx.frame, x1, y1, x2, y2)
    person_score = person_ratio_score(x1, y1, x2, y2, ctx.person_boxes)
    speed_score = history_speed_score(cx, cy, ctx.recent_points)

    return (
        0.28 * conf
        + 0.12 * aspect_score
        + 0.12 * size_score
        + 0.10 * motion_score
        + 0.18 * grass_score
        + 0.12 * person_score
        + 0.08 * speed_score
    )


def pick_best_ball(
    result,
    frame_w: int,
    frame_h: int,
    min_conf: float,
    ctx: BallScoreContext | None = None,
):
    """Keep only the single detection most likely to be the soccer ball."""
    if result.boxes is None or len(result.boxes) == 0:
        return result, None

    if ctx is None:
        ctx = BallScoreContext()

    best_i = -1
    best_score = -1.0
    for i, box in enumerate(result.boxes):
        conf = float(box.conf[0])
        if conf < min_conf:
            continue
        x1, y1, x2, y2 = map(float, box.xyxy[0])
        score = ball_likeness_score(x1, y1, x2, y2, conf, frame_w, frame_h, ctx)
        if ctx.use_heuristics and score < ctx.min_score:
            continue
        if score > best_score:
            best_score = score
            best_i = i

    if best_i < 0:
        result.boxes = None
        return result, None

    result.boxes = result.boxes[[best_i]]
    box = result.boxes[0]
    x1, y1, x2, y2 = map(float, box.xyxy[0])
    center = ((x1 + x2) / 2, (y1 + y2) / 2)
    return result, center


def select_single_ball_track(
    tracks: np.ndarray,
    frame_w: int,
    frame_h: int,
    ctx: BallScoreContext | None = None,
) -> np.ndarray:
    """One ball per match — pick the best track when multiple exist."""
    if tracks is None or len(tracks) == 0:
        return np.empty((0, 8), dtype=np.float32)
    if len(tracks) == 1:
        return tracks

    if ctx is None:
        ctx = BallScoreContext()

    best_i = 0
    best_score = -1.0
    for i, row in enumerate(tracks):
        x1, y1, x2, y2 = map(float, row[:4])
        conf = float(row[5])
        score = ball_likeness_score(x1, y1, x2, y2, conf, frame_w, frame_h, ctx)
        if score > best_score:
            best_score = score
            best_i = i
    return tracks[best_i : best_i + 1]


def filter_ball_detections(
    result,
    frame_w: int,
    frame_h: int,
    min_conf: float,
    ctx: BallScoreContext | None = None,
):
    """Drop detections that are too large/small or not ball-shaped — reduces false positives."""
    if result.boxes is None or len(result.boxes) == 0:
        return result

    if ctx is None:
        ctx = BallScoreContext()

    frame_area = frame_w * frame_h
    keep = []
    for i, box in enumerate(result.boxes):
        conf = float(box.conf[0])
        if conf < min_conf:
            continue
        x1, y1, x2, y2 = map(float, box.xyxy[0])
        w, h = x2 - x1, y2 - y1
        area = w * h
        if area < 16 or area > frame_area * 0.003:
            continue
        aspect = w / h if h > 0 else 0
        if aspect < 0.45 or aspect > 2.2:
            continue
        if ctx.use_heuristics:
            score = ball_likeness_score(x1, y1, x2, y2, conf, frame_w, frame_h, ctx)
            if score < ctx.min_score:
                continue
        keep.append(i)

    if not keep:
        result.boxes = None
        return result

    idx = torch.tensor(keep, dtype=torch.long)
    result.boxes = result.boxes[idx]
    return result


@dataclass
class DetPoint:
    frame_idx: int
    cx: float
    cy: float
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class BallDisplay:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    track_id: int
    is_pred: bool = False
    is_recover: bool = False


class SingleBallTracker:
    """One ball: confirm 3 hits in 9 frames, Kalman predict, re-acquire after pass."""
    
    def __init__(
        self,
        confirm_hits: int = 3,
        confirm_window: int = 9,
        cluster_radius: float = 90.0,
        max_coast: int = 30,
        use_heuristics: bool = False,
        heuristic_min_score: float = 0.22,
    ) -> None:
        self.confirm_hits = confirm_hits
        self.confirm_window = confirm_window
        self.cluster_radius = cluster_radius
        self.max_coast = max_coast
        self.use_heuristics = use_heuristics
        self.heuristic_min_score = heuristic_min_score
        self.state = "OFF"  # OFF | TRACKING | LOST
        self.track_id = 1
        self.det_buffer: deque[DetPoint] = deque()
        self.miss_streak = 0
        self.coast_frames = 0
        self.avg_w = 12.0
        self.avg_h = 12.0
        self.last_score = 0.0
        self.kf = self._new_kalman()
        self._kalman_ready = False

    def _score_context(
        self,
        frame: np.ndarray | None,
        person_boxes: list[tuple[float, float, float, float]] | None,
        frame_idx: int,
    ) -> BallScoreContext:
        anchor = self.predict_center()
        if self.state == "OFF" and anchor is None and self.det_buffer:
            last = self.det_buffer[-1]
            anchor = (last.cx, last.cy)
        recent = [(p.cx, p.cy, p.frame_idx) for p in self.det_buffer]
        return BallScoreContext(
            frame=frame,
            person_boxes=person_boxes,
            prev_center=anchor,
            recent_points=recent,
            use_heuristics=self.use_heuristics,
            min_score=self.heuristic_min_score,
        )

    @staticmethod
    def _new_kalman() -> cv2.KalmanFilter:
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32
        )
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.05
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.2
        kf.errorCovPost = np.eye(4, dtype=np.float32)
        return kf

    def predict_center(self) -> tuple[float, float] | None:
        if not self._kalman_ready:
            return None
        state = self.kf.statePre if self.kf.statePre is not None else self.kf.statePost
        return float(state[0, 0]), float(state[1, 0])

    def _recent_points(self, frame_idx: int) -> list[DetPoint]:
        return [p for p in self.det_buffer if frame_idx - p.frame_idx < self.confirm_window]

    def _best_cluster(self, frame_idx: int) -> list[DetPoint] | None:
        points = self._recent_points(frame_idx)
        if len(points) < self.confirm_hits:
            return None
        best: list[DetPoint] | None = None
        for seed in points:
            cluster = [
                p for p in points
                if ((p.cx - seed.cx) ** 2 + (p.cy - seed.cy) ** 2) ** 0.5 <= self.cluster_radius
            ]
            if len(cluster) >= self.confirm_hits and (best is None or len(cluster) > len(best)):
                best = cluster
        return best

    def _init_kalman(self, cx: float, cy: float) -> None:
        self.kf.statePost = np.array([[cx], [cy], [0], [0]], dtype=np.float32)
        self.kf.statePre = self.kf.statePost.copy()
        self._kalman_ready = True

    def _kalman_predict(self) -> tuple[float, float]:
        pred = self.kf.predict()
        return float(pred[0, 0]), float(pred[1, 0])

    def _kalman_correct(self, cx: float, cy: float) -> None:
        self.kf.correct(np.array([[cx], [cy]], dtype=np.float32))

    def _start_track(self, cluster: list[DetPoint], recovery: bool = False) -> None:
        cx = float(np.mean([p.cx for p in cluster]))
        cy = float(np.mean([p.cy for p in cluster]))
        ws = [p.x2 - p.x1 for p in cluster]
        hs = [p.y2 - p.y1 for p in cluster]
        self.avg_w = float(np.mean(ws))
        self.avg_h = float(np.mean(hs))
        self.last_score = float(np.mean([p.conf for p in cluster]))
        self._init_kalman(cx, cy)
        self.state = "TRACKING"
        self.miss_streak = 0
        self.coast_frames = 0
        if recovery:
            self.track_id += 1

    def _box_from_center(self, cx: float, cy: float) -> tuple[float, float, float, float]:
        hw, hh = self.avg_w / 2, self.avg_h / 2
        return cx - hw, cy - hh, cx + hw, cy + hh

    def _add_detection(
        self,
        frame_idx: int,
        result,
        frame_w: int,
        frame_h: int,
        min_conf: float,
        frame: np.ndarray | None = None,
        person_boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> None:
        if result.boxes is None or len(result.boxes) == 0:
            return
        ctx = self._score_context(frame, person_boxes, frame_idx)
        filtered, center = pick_best_ball(result, frame_w, frame_h, min_conf, ctx)
        if center is None or filtered.boxes is None:
            return
        box = filtered.boxes[0]
        x1, y1, x2, y2 = map(float, box.xyxy[0])
        conf = float(box.conf[0])
        cx, cy = center
        self.det_buffer.append(DetPoint(frame_idx, cx, cy, conf, x1, y1, x2, y2))
        while self.det_buffer and frame_idx - self.det_buffer[0].frame_idx >= self.confirm_window:
            self.det_buffer.popleft()

    def _match_detection(
        self,
        result,
        frame_w: int,
        frame_h: int,
        min_conf: float,
        frame_idx: int,
        frame: np.ndarray | None = None,
        person_boxes: list[tuple[float, float, float, float]] | None = None,
        loose: bool = False,
    ) -> DetPoint | None:
        if result.boxes is None or len(result.boxes) == 0:
            return None
        anchor = self.predict_center()
        if anchor is None:
            return None
        gate = max(frame_w, frame_h) * (0.18 if loose else 0.12)
        ctx = self._score_context(frame, person_boxes, frame_idx)
        best: DetPoint | None = None
        best_score = -1.0
        for box in result.boxes:
            conf = float(box.conf[0])
            if conf < min_conf:
                continue
            x1, y1, x2, y2 = map(float, box.xyxy[0])
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            dist = ((cx - anchor[0]) ** 2 + (cy - anchor[1]) ** 2) ** 0.5
            if dist > gate:
                continue
            score = ball_likeness_score(x1, y1, x2, y2, conf, frame_w, frame_h, ctx)
            if ctx.use_heuristics and score < ctx.min_score:
                continue
            dist_penalty = 1.0 - (dist / gate) * 0.25
            combined = score * dist_penalty
            if combined > best_score:
                best_score = combined
                best = DetPoint(-1, cx, cy, conf, x1, y1, x2, y2)
        return best

    def update(
        self,
        frame_idx: int,
        run_yolo: bool,
        result,
        frame_w: int,
        frame_h: int,
        min_conf: float,
        frame: np.ndarray | None = None,
        person_boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> BallDisplay | None:
        is_recover = False

        if self.state in ("TRACKING", "LOST") and self._kalman_ready:
            self._kalman_predict()

        if run_yolo and result is not None:
            self._add_detection(frame_idx, result, frame_w, frame_h, min_conf, frame, person_boxes)

            if self.state == "OFF":
                cluster = self._best_cluster(frame_idx)
                if cluster:
                    self._start_track(cluster)
                    cx, cy = self.predict_center() or (0.0, 0.0)
                    x1, y1, x2, y2 = self._box_from_center(cx, cy)
                    return BallDisplay(x1, y1, x2, y2, self.last_score, self.track_id)

            elif self.state == "TRACKING":
                matched = self._match_detection(
                    result, frame_w, frame_h, min_conf, frame_idx, frame, person_boxes
                )
                if matched:
                    self._kalman_correct(matched.cx, matched.cy)
                    self.avg_w = 0.8 * self.avg_w + 0.2 * (matched.x2 - matched.x1)
                    self.avg_h = 0.8 * self.avg_h + 0.2 * (matched.y2 - matched.y1)
                    self.last_score = matched.conf
                    self.miss_streak = 0
                    self.coast_frames = 0
                else:
                    self.miss_streak += 1
                    if self.miss_streak >= 2:
                        self.state = "LOST"
                        self.coast_frames = 0

            elif self.state == "LOST":
                cluster = self._best_cluster(frame_idx)
                matched = self._match_detection(
                    result, frame_w, frame_h, min_conf, frame_idx, frame, person_boxes, loose=True
                )
                if cluster:
                    self._start_track(cluster, recovery=True)
                    is_recover = True
                    cx, cy = self.predict_center() or (0.0, 0.0)
                    x1, y1, x2, y2 = self._box_from_center(cx, cy)
                    return BallDisplay(x1, y1, x2, y2, self.last_score, self.track_id, is_recover=True)
                elif matched:
                    self._kalman_correct(matched.cx, matched.cy)
                    self.last_score = matched.conf
                    self.state = "TRACKING"
                    self.miss_streak = 0
                    self.coast_frames = 0
                    is_recover = True

        if self.state == "TRACKING":
            cx, cy = self.predict_center() or (0.0, 0.0)
            x1, y1, x2, y2 = self._box_from_center(cx, cy)
            return BallDisplay(x1, y1, x2, y2, self.last_score, self.track_id, is_pred=not run_yolo, is_recover=is_recover)

        if self.state == "LOST" and self._kalman_ready:
            self.coast_frames += 1
            if self.coast_frames > self.max_coast:
                self.state = "OFF"
                self._kalman_ready = False
                return None
            cx, cy = self.predict_center() or (0.0, 0.0)
            x1, y1, x2, y2 = self._box_from_center(cx, cy)
            return BallDisplay(x1, y1, x2, y2, self.last_score, self.track_id, is_pred=True, is_recover=False)

        return None


class MotionFilter:
    """Remove static false tracks (penalty spot, fixed logos)."""

    def __init__(self, window: int = 25, min_disp: float = 12.0) -> None:
        self.window = window
        self.min_disp = min_disp
        self.history: dict[int, deque[tuple[float, float]]] = {}

    def update(self, track_id: int, cx: float, cy: float) -> bool:
        if self.min_disp <= 0:
            return True
        pts = self.history.setdefault(track_id, deque(maxlen=self.window))
        pts.append((cx, cy))
        if len(pts) < self.window:
            return True
        x0, y0 = pts[0]
        x1, y1 = pts[-1]
        disp = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        return disp >= self.min_disp

    def prune(self, active_ids: set[int]) -> None:
        for tid in list(self.history):
            if tid not in active_ids:
                del self.history[tid]


class TrackHitCounter:
    """Require several detections before showing a track."""

    def __init__(self, min_hits: int = 3) -> None:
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


def expand_box_for_draw(x1: int, y1: int, x2: int, y2: int, min_size: int = MIN_DRAW_SIZE) -> tuple[int, int, int, int]:
    """Enlarge very small boxes so track overlays remain visible on video."""
    w, h = x2 - x1, y2 - y1
    if w >= min_size and h >= min_size:
        return x1, y1, x2, y2
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(min_size / 2, w / 2, h / 2)
    return int(cx - half), int(cy - half), int(cx + half), int(cy + half)


def draw_track_box(
    frame,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    label: str,
    color: tuple[int, int, int],
    thickness: int = BOX_THICKNESS,
) -> None:
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    (tw, th), base = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)
    top = max(y1 - th - base - 6, 0)
    cv2.rectangle(frame, (x1, top), (x1 + tw + 8, top + th + base + 6), color, -1)
    cv2.putText(frame, label, (x1 + 4, top + th + 2), FONT, FONT_SCALE, (255, 255, 255), FONT_THICKNESS, cv2.LINE_AA)


def draw_single_ball(frame, display: BallDisplay | None, det_result, run_yolo: bool) -> bool:
    """Draw blue tracked ball; orange only when confirming (no track yet)."""
    if display is not None:
        x1, y1, x2, y2 = map(int, [display.x1, display.y1, display.x2, display.y2])
        x1, y1, x2, y2 = expand_box_for_draw(x1, y1, x2, y2)
        suffix = ""
        if display.is_recover:
            suffix += " recover"
        if display.is_pred:
            suffix += " pred"
        draw_track_box(
            frame,
            x1,
            y1,
            x2,
            y2,
            f"Ball #{display.track_id} {display.score:.2f}{suffix}",
            BALL_COLOR,
            TRACK_BOX_THICKNESS,
        )
        return True

    if run_yolo and det_result is not None and det_result.boxes is not None and len(det_result.boxes):
        box = det_result.boxes[0]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        x1, y1, x2, y2 = expand_box_for_draw(x1, y1, x2, y2)
        conf = float(box.conf[0])
        draw_track_box(frame, x1, y1, x2, y2, f"Ball det {conf:.2f}", (0, 165, 255))
        return True

    return False


def draw_tracks(
    frame,
    tracks: np.ndarray,
    class_id: int,
    label_prefix: str,
    color: tuple[int, int, int],
    hit_counter: TrackHitCounter,
    motion_filter: MotionFilter,
) -> None:
    if tracks is None or len(tracks) == 0:
        return

    active_ids: set[int] = set()
    for row in tracks:
        x1, y1, x2, y2 = map(int, row[:4])
        track_id = int(row[4])
        score = float(row[5])
        cls_id = int(row[6])
        if cls_id != class_id:
            continue

        active_ids.add(track_id)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if not hit_counter.visible(track_id):
            continue
        if not motion_filter.update(track_id, cx, cy):
            continue

        draw_track_box(frame, x1, y1, x2, y2, f"{label_prefix} #{track_id} {score:.2f}", color)

    hit_counter.prune(active_ids)
    motion_filter.prune(active_ids)


def load_model(model_name: str, device: torch.device, imgsz: int, use_half: bool, ball_class: int) -> YOLO:
    print(f"Loading model: {model_name}")
    model = YOLO(model_name)
    warmup = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    model.predict(warmup, classes=[ball_class], imgsz=imgsz, device=device, half=use_half, verbose=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"Model : ready on {device}" + (" (FP16)" if use_half and device.type == "cuda" else ""))
    return model


def detect_objects(
    model: YOLO,
    frame: np.ndarray,
    classes: list[int],
    conf: float,
    imgsz: int,
    device: torch.device,
    use_half: bool,
):
    return model.predict(
        frame,
        classes=classes,
        conf=conf,
        imgsz=imgsz,
        device=device,
        half=use_half,
        verbose=False,
    )[0]


def process_video(
    input_path: Path,
    output_path: Path,
    model_name: str,
    ball_class: int,
    conf_ball: float,
    conf_person: float,
    imgsz_ball: int,
    device_str: str,
    use_half: bool,
    detect_interval: int,
    track_person: bool,
    min_track_frames: int,
    static_filter_px: float,
    confirm_hits: int,
    confirm_window: int,
    recover_coast: int,
    ball_heuristics: bool,
    heuristic_min_score: float,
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
    model = load_model(model_name, device, imgsz_ball, use_half, ball_class)

    ball_logic = SingleBallTracker(
        confirm_hits=confirm_hits,
        confirm_window=confirm_window,
        max_coast=recover_coast,
        use_heuristics=ball_heuristics,
        heuristic_min_score=heuristic_min_score,
    )
    detect_persons = track_person or ball_heuristics
    person_tracker = make_tracker(conf_person) if track_person else None
    person_hits = TrackHitCounter(min_track_frames) if track_person else None
    person_motion = MotionFilter(min_disp=static_filter_px * 2) if track_person else None

    print(f"Input : {input_path}")
    print(f"Output: {output_path} (temp: {temp_path.name})")
    print(f"Video : {width}x{height} @ {fps:.2f} FPS, {frame_count} frames")
    print(f"Mode  : single-ball Kalman | YOLO every {detect_interval} frames")
    print(f"Ball  : class={ball_class}, conf>={conf_ball:.2f}, confirm {confirm_hits}-in-{confirm_window}, recover coast {recover_coast}f")
    if ball_heuristics:
        print(f"Heur  : grass + person-ratio + motion (min score {heuristic_min_score:.2f})")
    if detect_persons:
        print(f"Person: conf={conf_person:.2f}, same interval" + ("" if track_person else " (for ball scoring only)"))
    print("NOTE  : Wait for 'Done. Saved to:' before opening the MP4.")
    print("Processing...")

    frame_idx = 0
    yolo_det_total = 0
    draw_total = 0
    recover_total = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            run_yolo = frame_idx % detect_interval == 0
            ball_result = None
            person_boxes: list[tuple[float, float, float, float]] = []
            person_result = None

            if run_yolo and detect_persons:
                person_result = detect_objects(
                    model, frame, [PERSON_CLASS], conf_person, imgsz_ball, device, use_half
                )
                person_boxes = extract_person_boxes(person_result)

            if run_yolo:
                ball_result = detect_objects(
                    model, frame, [ball_class], conf_ball, imgsz_ball, device, use_half
                )
                filter_ctx = BallScoreContext(
                    frame=frame if ball_heuristics else None,
                    person_boxes=person_boxes if ball_heuristics else None,
                    prev_center=ball_logic.predict_center(),
                    recent_points=[(p.cx, p.cy, p.frame_idx) for p in ball_logic.det_buffer],
                    use_heuristics=ball_heuristics,
                    min_score=heuristic_min_score,
                )
                ball_result = filter_ball_detections(ball_result, width, height, conf_ball, filter_ctx)
                if ball_result.boxes is not None and len(ball_result.boxes):
                    yolo_det_total += 1

            display = ball_logic.update(
                frame_idx, run_yolo, ball_result, width, height, conf_ball, frame, person_boxes
            )
            if display is not None and display.is_recover:
                recover_total += 1

            if draw_single_ball(frame, display, ball_result, run_yolo):
                draw_total += 1

            if track_person and person_tracker is not None and person_hits is not None and person_motion is not None:
                if run_yolo and person_result is not None:
                    person_boxes_track = boxes_for_tracker(result_to_boxes(person_result, orig_shape))
                    person_tracker.update(person_boxes_track, frame)
                else:
                    person_tracker.update(boxes_for_tracker(empty_boxes(orig_shape)), frame)

                person_tracks = collect_tracker_outputs(person_tracker)
                if len(person_tracks):
                    person_hits.register({int(t[4]) for t in person_tracks})

                draw_tracks(
                    frame, person_tracks, PERSON_CLASS, "Person", PERSON_COLOR, person_hits, person_motion
                )

            writer.write(frame)
            frame_idx += 1
            if frame_count > 0 and frame_idx % 30 == 0:
                pct = 100.0 * frame_idx / frame_count
                yolo_tag = " [YOLO]" if run_yolo else ""
                print(f"  {frame_idx}/{frame_count} frames ({pct:.1f}%){yolo_tag}")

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
    print(f"Stats : YOLO dets={yolo_det_total}, overlays={draw_total}, recoveries={recover_total}")


def main() -> None:
    args = parse_args()
    process_video(
        args.input,
        args.output,
        args.model,
        args.ball_class,
        args.conf_ball,
        args.conf_person,
        args.imgsz_ball,
        args.device,
        args.half,
        args.detect_interval,
        args.track_person,
        args.min_track_frames,
        args.static_filter_px,
        args.confirm_hits,
        args.confirm_window,
        args.recover_coast,
        args.ball_heuristics,
        args.heuristic_min_score,
    )


if __name__ == "__main__":
    main()
