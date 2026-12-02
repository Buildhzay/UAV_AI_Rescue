"""
Module 1 — UAV Video Input.

Đọc video từ: file (mp4/avi...), webcam (chỉ số "0", "1"...) hoặc luồng mạng
của UAV (rtsp://, http://, udp://...). Hỗ trợ phát / tạm dừng / dừng, báo trạng
thái kết nối và kiểm tra lỗi nguồn video.

Với file video, chế độ `realtime=True` mô phỏng một luồng camera trực tiếp:
nếu máy xử lý chậm hơn tốc độ video, các frame bị trễ sẽ được bỏ qua
(giống camera UAV thật — không thể "chờ" camera).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np

from app.config import resolve_path


class SourceState(str, Enum):
    IDLE = "idle"            # chưa mở
    CONNECTED = "connected"  # đã mở, đang phát
    PAUSED = "paused"
    STOPPED = "stopped"
    ENDED = "ended"          # hết video (file, không lặp)
    ERROR = "error"


class VideoSourceError(RuntimeError):
    pass


@dataclass
class FramePacket:
    frame: np.ndarray
    index: int           # chỉ số frame trong nguồn
    video_time_s: float  # thời điểm trong video (giây)
    wall_time: float     # time.time() khi đọc


def parse_source(source: str | int) -> tuple[str, str | int]:
    """Phân loại nguồn: ('webcam', 0) | ('stream', url) | ('file', path)."""
    if isinstance(source, int):
        return "webcam", source
    s = str(source).strip()
    if s.isdigit():
        return "webcam", int(s)
    if "://" in s:
        return "stream", s
    return "file", str(resolve_path(s))


class VideoSource:
    def __init__(self, source: str | int, loop: bool = True, realtime: bool = True,
                 reconnect_attempts: int = 3):
        self.source_raw = source
        self.kind, self.target = parse_source(source)
        self.loop = loop
        self.realtime = realtime
        self.reconnect_attempts = reconnect_attempts

        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.RLock()
        self.state = SourceState.IDLE
        self.error: str | None = None
        self.fps: float = 0.0
        self.frame_count: int = 0
        self.width: int = 0
        self.height: int = 0
        self.frame_index: int = -1
        self.dropped_frames: int = 0
        self._play_start_wall: float = 0.0
        self._play_start_index: int = 0

    # ------------------------------------------------------------------ open
    def open(self) -> None:
        with self._lock:
            self._release()
            if self.kind == "file" and not Path(self.target).exists():
                self._fail(f"Không tìm thấy file video: {self.target}")
            cap = cv2.VideoCapture(self.target)
            if not cap.isOpened():
                cap.release()
                self._fail(f"Không mở được nguồn video: {self.source_raw}")
            self._cap = cap
            self.fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            if self.fps <= 1 or self.fps > 240:  # webcam/stream đôi khi trả giá trị lạ
                self.fps = 25.0
            self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if self.kind == "file" else 0
            self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            self.frame_index = -1
            self.dropped_frames = 0
            self.error = None
            self.state = SourceState.CONNECTED
            self._reset_clock()

    def _fail(self, msg: str) -> None:
        self.state = SourceState.ERROR
        self.error = msg
        raise VideoSourceError(msg)

    def _reset_clock(self) -> None:
        self._play_start_wall = time.monotonic()
        self._play_start_index = self.frame_index + 1

    # -------------------------------------------------------------- controls
    def play(self) -> None:
        with self._lock:
            if self.state in (SourceState.IDLE, SourceState.STOPPED, SourceState.ENDED, SourceState.ERROR):
                self.open()
            elif self.state == SourceState.PAUSED:
                self.state = SourceState.CONNECTED
                self._reset_clock()

    def pause(self) -> None:
        with self._lock:
            if self.state == SourceState.CONNECTED:
                self.state = SourceState.PAUSED

    def stop(self) -> None:
        with self._lock:
            self._release()
            self.state = SourceState.STOPPED

    def close(self) -> None:
        self.stop()

    def _release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # ------------------------------------------------------------------ read
    def read(self) -> FramePacket | None:
        """Đọc frame tiếp theo. Trả None nếu đang tạm dừng / đã dừng / hết video."""
        with self._lock:
            if self.state != SourceState.CONNECTED or self._cap is None:
                return None

            if self.realtime and self.kind == "file":
                self._pace()

            ok, frame = self._cap.read()
            if not ok or frame is None:
                return self._handle_read_failure()

            self.frame_index += 1
            t_video = self.frame_index / self.fps if self.fps else 0.0
            return FramePacket(frame=frame, index=self.frame_index,
                               video_time_s=t_video, wall_time=time.time())

    def _pace(self) -> None:
        """Giữ tốc độ phát đúng FPS gốc; bỏ frame nếu xử lý bị trễ."""
        elapsed = time.monotonic() - self._play_start_wall
        expected_index = self._play_start_index + int(elapsed * self.fps)
        next_index = self.frame_index + 1
        if next_index < expected_index:
            # Trễ: bỏ qua các frame cũ (grab nhanh hơn read vì không giải mã ảnh)
            to_skip = min(expected_index - next_index, 30)
            for _ in range(to_skip):
                if not self._cap.grab():
                    break
                self.frame_index += 1
                self.dropped_frames += 1
        elif next_index > expected_index:
            # Sớm: chờ tới đúng thời điểm của frame
            wait = (next_index - self._play_start_index) / self.fps - elapsed
            if wait > 0:
                time.sleep(min(wait, 0.5))

    def _handle_read_failure(self) -> FramePacket | None:
        if self.kind == "file":
            if self.loop and self.frame_index > 0:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.frame_index = -1
                self._reset_clock()
                ok, frame = self._cap.read()
                if ok:
                    self.frame_index = 0
                    return FramePacket(frame, 0, 0.0, time.time())
            self.state = SourceState.ENDED
            return None
        # Webcam/stream: thử kết nối lại (mất sóng tạm thời)
        for attempt in range(1, self.reconnect_attempts + 1):
            time.sleep(0.5 * attempt)
            try:
                self.open()
                ok, frame = self._cap.read()
                if ok:
                    self.frame_index = 0
                    return FramePacket(frame, 0, 0.0, time.time())
            except VideoSourceError:
                continue
        self.state = SourceState.ERROR
        self.error = "Mất kết nối nguồn video và không khôi phục được"
        return None

    # ---------------------------------------------------------------- status
    def status(self) -> dict:
        return {
            "source": str(self.source_raw),
            "kind": self.kind,
            "state": self.state.value,
            "error": self.error,
            "fps": round(self.fps, 2),
            "width": self.width,
            "height": self.height,
            "frame_index": self.frame_index,
            "frame_count": self.frame_count,
            "dropped_frames": self.dropped_frames,
            "loop": self.loop,
        }


def list_video_files(folder: Path) -> list[str]:
    """Liệt kê video trong thư mục, trả đường dẫn tương đối so với gốc dự án nếu được."""
    from app.config import PROJECT_ROOT

    exts = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
    if not folder.exists():
        return []
    out = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in exts:
            try:
                out.append(p.resolve().relative_to(PROJECT_ROOT).as_posix())
            except ValueError:
                out.append(str(p))
    return out
