"""
Pipeline xử lý 1 frame (Bước 4 → 7 của quy trình vận hành):

    frame ─► Preprocess (OpenCV) ─► Detect (YOLOv8) ─► Track (ByteTrack-style)
          ─► Localize (ground projection) ─► FrameResult (+ ảnh có vẽ overlay)

Đo thời gian từng giai đoạn để báo cáo FPS và độ trễ THỰC TẾ.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.core.detector import BaseDetector, Detection
from app.core.image_preprocessing import Preprocessor
from app.core.localization import CameraModel, LocationEstimate, UAVPose, VictimLocalizer
from app.core.tracker import ByteTracker, Track

# Màu BGR theo quy ước giao diện
COLOR_ACTIVE = (255, 160, 40)    # xanh dương
COLOR_PRIORITY = (40, 40, 235)   # đỏ
COLOR_TENTATIVE = (0, 165, 255)  # cam


@dataclass
class TrackedVictim:
    track: Track
    location: LocationEstimate

    def to_dict(self) -> dict:
        d = self.track.to_dict()
        d["location"] = self.location.to_dict()
        return d


@dataclass
class FrameResult:
    frame_index: int
    timestamp: float
    pose: UAVPose
    detections: list[Detection]
    victims: list[TrackedVictim]
    new_track_ids: list[int]
    timings_ms: dict
    annotated: np.ndarray | None = None
    image_size: tuple[int, int] = (0, 0)  # (w, h) của ảnh đã tiền xử lý


@dataclass
class PerfStats:
    """FPS và độ trễ trung bình trượt trên cửa sổ N frame gần nhất."""
    window: int = 60
    _times: deque = field(default_factory=lambda: deque(maxlen=60))
    _lat: dict = field(default_factory=lambda: {k: deque(maxlen=60) for k in
                                                 ("preprocess", "inference", "tracking", "localization", "total")})
    frames: int = 0

    def add(self, timings: dict) -> None:
        self._times.append(time.perf_counter())
        for k, v in timings.items():
            if k in self._lat:
                self._lat[k].append(v)
        self.frames += 1

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else 0.0

    def latency(self) -> dict:
        out = {k: round(float(np.mean(v)), 2) if v else 0.0 for k, v in self._lat.items()}
        tot = self._lat["total"]
        out["total_p95"] = round(float(np.percentile(tot, 95)), 2) if tot else 0.0
        return out

    def snapshot(self) -> dict:
        return {"fps": round(self.fps, 2), "latency_ms": self.latency(), "frames": self.frames}


class RescuePipeline:
    def __init__(self, detector: BaseDetector, preprocessor: Preprocessor | None = None,
                 tracker: ByteTracker | None = None, localizer: VictimLocalizer | None = None,
                 hfov_deg: float = 70.0, draw: bool = True):
        self.detector = detector
        self.preprocessor = preprocessor or Preprocessor()
        self.tracker = tracker or ByteTracker()
        self.localizer = localizer or VictimLocalizer()
        self.hfov_deg = hfov_deg
        self.draw = draw
        self.stats = PerfStats()

    def process(self, frame: np.ndarray, frame_index: int, pose: UAVPose) -> FrameResult:
        t_start = time.perf_counter()

        t0 = time.perf_counter()
        img = self.preprocessor.process(frame)
        t_pre = (time.perf_counter() - t0) * 1000

        # Nếu ảnh bị resize, detector "simulated" (dựa trên tọa độ gốc) cần quy đổi
        scale_x = img.shape[1] / frame.shape[1]
        scale_y = img.shape[0] / frame.shape[0]

        t0 = time.perf_counter()
        dets = self.detector.detect(img, frame_index)
        if self.detector.backend == "simulated" and (scale_x != 1 or scale_y != 1):
            for d in dets:
                d.x1 *= scale_x; d.x2 *= scale_x; d.y1 *= scale_y; d.y2 *= scale_y
        t_inf = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        tracks = self.tracker.update(dets, frame_index)
        t_trk = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        h, w = img.shape[:2]
        cam = CameraModel(w, h, self.hfov_deg)
        victims = [TrackedVictim(t, self.localizer.estimate(t.bbox, pose, cam)) for t in tracks]
        new_ids = [t.track_id for t in tracks if t.just_confirmed]
        t_loc = (time.perf_counter() - t0) * 1000

        annotated = self._annotate(img, dets, victims, pose) if self.draw else None
        total = (time.perf_counter() - t_start) * 1000
        timings = {"preprocess": t_pre, "inference": t_inf, "tracking": t_trk,
                   "localization": t_loc, "total": total}
        self.stats.add(timings)
        return FrameResult(frame_index, time.time(), pose, dets, victims, new_ids,
                           {k: round(v, 2) for k, v in timings.items()}, annotated, (w, h))

    # ------------------------------------------------------------ vẽ overlay
    def _annotate(self, img: np.ndarray, dets: list[Detection], victims: list[TrackedVictim],
                  pose: UAVPose) -> np.ndarray:
        out = img.copy()
        tracked_boxes = {v.track.track_id for v in victims}
        # Detection chưa thành track xác nhận: viền cam mảnh
        if len(dets) and len(victims) < len(dets):
            for d in dets:
                cv2.rectangle(out, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), COLOR_TENTATIVE, 1)
        for v in victims:
            t = v.track
            color = COLOR_PRIORITY if t.priority else COLOR_ACTIVE
            x1, y1, x2, y2 = [int(round(c)) for c in t.bbox]
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            label = f"ID {t.track_id} | {t.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            ty = max(y1 - 4, th + 4)
            cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), color, -1)
            cv2.putText(out, label, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        # HUD góc trên trái
        stats = self.stats
        hud = [f"FPS {stats.fps:4.1f}  |  {self.detector.backend.upper()}",
               f"ALT {pose.altitude_m:4.0f}m  HDG {pose.heading_deg:5.1f}  BAT {pose.battery_pct:3.0f}%",
               f"Tracked: {len(tracked_boxes)}" + ("  [SIMULATED GPS]" if pose.is_simulated else "")]
        for i, line in enumerate(hud):
            y = 20 + i * 18
            cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        return out
