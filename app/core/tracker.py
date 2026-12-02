"""
Module 4 — Object Tracking.

Cài đặt một tracker theo ý tưởng của ByteTrack (Zhang et al., 2022):
  1. Dự đoán vị trí track bằng mô hình vận tốc không đổi.
  2. Ghép (association) detection ĐỘ TIN CẬY CAO với các track bằng IoU +
     thuật toán Hungarian.
  3. Ghép tiếp detection ĐỘ TIN CẬY THẤP với các track còn lại — giúp giữ ID
     khi người bị che khuất một phần (điểm khác biệt chính của ByteTrack).
  4. Detection cao chưa ghép → tạo track mới (trạng thái "tentative").
  5. Track chỉ được "confirmed" sau `min_hits` lần xuất hiện → hạn chế báo
     động giả và bản ghi trùng lặp.

Vì UAV di chuyển nên vật thể nhỏ có thể dịch chuyển nhiều pixel giữa 2 frame
(IoU = 0). Ta bổ sung độ tương đồng theo khoảng cách tâm để ghép tốt hơn.

Tracker này độc lập với detector nên dùng được với YOLO, ONNX, HOG, simulated.
(Nếu muốn, YoloDetector cũng hỗ trợ ByteTrack/BoT-SORT gốc của Ultralytics.)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from app.core.detector import Detection

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # pragma: no cover - SciPy là dependency nhưng vẫn có dự phòng
    linear_sum_assignment = None


class TrackState(str, Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    REMOVED = "removed"


@dataclass
class Track:
    track_id: int
    bbox: np.ndarray            # [x1, y1, x2, y2]
    confidence: float
    first_frame: int
    last_frame: int
    hits: int = 1
    time_since_update: int = 0
    state: TrackState = TrackState.TENTATIVE
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    best_confidence: float = 0.0
    priority: bool = False      # người vận hành đánh dấu ưu tiên cứu hộ
    history: deque = field(default_factory=lambda: deque(maxlen=120))  # (frame, cx, cy, conf)
    just_confirmed: bool = False  # True đúng 1 lần ở frame track vừa được xác nhận

    def predict(self, steps: int = 1) -> None:
        self.bbox = self.bbox + self.velocity * steps

    @property
    def center(self) -> tuple[float, float]:
        return float((self.bbox[0] + self.bbox[2]) / 2), float((self.bbox[1] + self.bbox[3]) / 2)

    def as_detection(self) -> Detection:
        return Detection(*map(float, self.bbox), confidence=self.confidence, track_id=self.track_id)

    def to_dict(self) -> dict:
        return {"track_id": self.track_id, "bbox": [round(float(v), 1) for v in self.bbox],
                "confidence": round(self.confidence, 4), "best_confidence": round(self.best_confidence, 4),
                "hits": self.hits, "state": self.state.value, "first_frame": self.first_frame,
                "last_frame": self.last_frame, "priority": self.priority}


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU giữa mọi cặp box: a (N,4), b (M,4) → (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    a = a[:, None, :]
    b = b[None, :, :]
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area_a + area_b - inter + 1e-9)


def similarity_matrix(tracks: np.ndarray, dets: np.ndarray) -> np.ndarray:
    """max(IoU, 0.5 × độ gần tâm) — độ gần = 1 - khoảng cách / (2 × đường chéo box)."""
    iou = iou_matrix(tracks, dets)
    if iou.size == 0:
        return iou
    tc = (tracks[:, None, :2] + tracks[:, None, 2:]) / 2
    dc = (dets[None, :, :2] + dets[None, :, 2:]) / 2
    dist = np.linalg.norm(tc - dc, axis=2)
    diag = np.linalg.norm(tracks[:, None, 2:] - tracks[:, None, :2], axis=2)
    dist_sim = np.clip(1 - dist / (2 * diag + 1e-9), 0, 1)
    return np.maximum(iou, 0.5 * dist_sim)


def _assign(sim: np.ndarray, threshold: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Ghép tối ưu (Hungarian). Trả về (cặp ghép, track chưa ghép, det chưa ghép)."""
    n, m = sim.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    if linear_sum_assignment is not None:
        rows, cols = linear_sum_assignment(-sim)
    else:  # ghép tham lam
        rows, cols, used_r, used_c = [], [], set(), set()
        for idx in np.argsort(-sim, axis=None):
            r, c = divmod(int(idx), m)
            if r not in used_r and c not in used_c:
                rows.append(r); cols.append(c); used_r.add(r); used_c.add(c)
    matches = [(int(r), int(c)) for r, c in zip(rows, cols) if sim[r, c] >= threshold]
    mr = {r for r, _ in matches}
    mc = {c for _, c in matches}
    return matches, [i for i in range(n) if i not in mr], [j for j in range(m) if j not in mc]


class ByteTracker:
    def __init__(self, high_thresh: float = 0.45, low_thresh: float = 0.15, match_thresh: float = 0.25,
                 max_lost: int = 30, min_hits: int = 3):
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.max_lost = max_lost
        self.min_hits = min_hits
        self.tracks: list[Track] = []
        self._next_id = 1
        self._last_frame: int | None = None
        self.priority_ids: set[int] = set()

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
        self._last_frame = None

    def mark_priority(self, track_id: int, value: bool = True) -> None:
        (self.priority_ids.add if value else self.priority_ids.discard)(track_id)
        for t in self.tracks:
            if t.track_id == track_id:
                t.priority = value

    def update(self, detections: list[Detection], frame_index: int) -> list[Track]:
        """Cập nhật tracker với detection của 1 frame. Trả về các track đang hiển thị."""
        steps = 1 if self._last_frame is None else max(1, frame_index - self._last_frame)
        self._last_frame = frame_index
        for t in self.tracks:
            t.predict(steps)
            t.just_confirmed = False

        dets = [d for d in detections if d.confidence >= self.low_thresh]
        high = [d for d in dets if d.confidence >= self.high_thresh]
        low = [d for d in dets if d.confidence < self.high_thresh]

        active = [t for t in self.tracks if t.state != TrackState.REMOVED]
        boxes_t = np.array([t.bbox for t in active], dtype=np.float32).reshape(-1, 4)

        # --- Vòng 1: detection độ tin cậy cao
        boxes_h = np.array([d.xyxy for d in high], dtype=np.float32).reshape(-1, 4)
        m1, un_t, un_h = _assign(similarity_matrix(boxes_t, boxes_h), self.match_thresh)
        for ti, di in m1:
            self._update_track(active[ti], high[di], frame_index, steps)

        # --- Vòng 2: detection độ tin cậy thấp với track còn lại (chỉ track đã confirmed)
        remain = [active[i] for i in un_t if active[i].state in (TrackState.CONFIRMED, TrackState.LOST)]
        boxes_r = np.array([t.bbox for t in remain], dtype=np.float32).reshape(-1, 4)
        boxes_l = np.array([d.xyxy for d in low], dtype=np.float32).reshape(-1, 4)
        m2, un_r, _ = _assign(similarity_matrix(boxes_r, boxes_l), max(self.match_thresh, 0.3))
        matched_ids = {active[ti].track_id for ti, _ in m1}
        for ri, di in m2:
            self._update_track(remain[ri], low[di], frame_index, steps)
            matched_ids.add(remain[ri].track_id)

        # --- Track không được ghép
        for t in active:
            if t.track_id in matched_ids:
                continue
            t.time_since_update += steps
            if t.state == TrackState.TENTATIVE and t.time_since_update > 2:
                t.state = TrackState.REMOVED
            elif t.state == TrackState.CONFIRMED:
                t.state = TrackState.LOST
            if t.state == TrackState.LOST and t.time_since_update > self.max_lost:
                t.state = TrackState.REMOVED

        # --- Detection cao chưa ghép → track mới
        for di in un_h:
            d = high[di]
            t = Track(self._next_id, d.xyxy.copy(), d.confidence, frame_index, frame_index,
                      best_confidence=d.confidence)
            t.history.append((frame_index, *t.center, d.confidence))
            if self.min_hits <= 1:
                t.state = TrackState.CONFIRMED
                t.just_confirmed = True
            self._next_id += 1
            self.tracks.append(t)

        self.tracks = [t for t in self.tracks if t.state != TrackState.REMOVED]
        return [t for t in self.tracks if t.state == TrackState.CONFIRMED and t.time_since_update == 0]

    def _update_track(self, t: Track, d: Detection, frame_index: int, steps: int) -> None:
        new_box = d.xyxy
        # Vận tốc = trung bình trượt của độ dịch chuyển mỗi frame (làm mượt)
        observed_v = (new_box - (t.bbox - t.velocity * steps)) / steps
        t.velocity = 0.6 * t.velocity + 0.4 * observed_v
        # Làm mượt box: tin detection nhiều hơn dự đoán
        t.bbox = 0.75 * new_box + 0.25 * t.bbox
        t.confidence = d.confidence
        t.best_confidence = max(t.best_confidence, d.confidence)
        t.hits += 1
        t.time_since_update = 0
        t.last_frame = frame_index
        t.history.append((frame_index, *t.center, d.confidence))
        if t.state == TrackState.TENTATIVE and t.hits >= self.min_hits:
            t.state = TrackState.CONFIRMED
            t.just_confirmed = True
        elif t.state == TrackState.LOST:
            t.state = TrackState.CONFIRMED
        if t.track_id in self.priority_ids:
            t.priority = True

    @property
    def total_created(self) -> int:
        return self._next_id - 1
