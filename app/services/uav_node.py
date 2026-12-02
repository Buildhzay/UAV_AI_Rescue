"""
UAV Node — phần mềm chạy "trên UAV" (hoặc máy tính mặt đất nối với camera UAV).

Nhiệm vụ: đọc video → pipeline AI → gửi kết quả về trung tâm chỉ huy.
UAV Node KHÔNG truy cập CSDL; nó chỉ giao tiếp qua `send(message)` — nhờ vậy
có thể chạy:
  * cùng tiến trình với server (LocalLink — mặc định, dễ demo), hoặc
  * ở tiến trình/máy khác qua WebSocket (scripts/uav_client.py).

Thông điệp gửi đi (dict; ảnh crop JPEG mã hóa base64, frame video là JPEG bytes thô — xem app/protocol.py):
  session_started | detections | frame | status | session_ended | error
Lệnh nhận về:
  start_session | stop_session | play | pause | set_params | mark_priority
"""
from __future__ import annotations

import base64
import logging
import queue
import threading
import time
from typing import Callable

import cv2

from app.config import Settings
from app.core.detector import BaseDetector, DetectorUnavailable, create_detector
from app.core.image_preprocessing import PreprocessConfig, Preprocessor
from app.core.pipeline import FrameResult, RescuePipeline
from app.core.tracker import ByteTracker
from app.core.video_source import SourceState, VideoSource, VideoSourceError
from app.services.telemetry_service import TelemetryProvider, telemetry_for_source

log = logging.getLogger("uav_node")

SendFn = Callable[[dict], None]


def encode_jpeg_bytes(img, quality: int = 70) -> bytes | None:
    """JPEG thô (dùng cho frame video: giao thức nhị phân, không base64)."""
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else None


def encode_jpeg(img, quality: int = 70) -> str | None:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


class UAVNode:
    def __init__(self, settings: Settings, send: SendFn, node_id: str = "UAV-01"):
        self.settings = settings
        self.send = send
        self.node_id = node_id
        self._commands: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._running = threading.Event()

        self.session_id: int | None = None
        self.source: VideoSource | None = None
        self.pipeline: RescuePipeline | None = None
        self.detector: BaseDetector | None = None
        self.telemetry: TelemetryProvider | None = None
        self.preprocess_cfg = PreprocessConfig()
        self.frame_skip = max(1, settings.frame_skip)
        self.stream_quality = settings.stream_jpeg_quality
        self._best_conf_sent: dict[int, float] = {}
        self._last_status = 0.0
        self._last_frame_sent = 0.0
        self.last_error: str | None = None

    # ------------------------------------------------------------ vòng đời
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._running.set()
        self._thread = threading.Thread(target=self._loop, name="uav-node", daemon=True)
        self._thread.start()

    def shutdown(self, timeout: float = 3.0) -> None:
        self._running.clear()
        if self._thread:
            self._thread.join(timeout)
        self._close_session("aborted", notify=False)

    def handle_command(self, cmd: dict) -> None:
        """Nhận lệnh từ trung tâm (thread-safe): xếp vào hàng đợi, vòng lặp sẽ xử lý."""
        self._commands.put(cmd)

    # -------------------------------------------------------------- xử lý lệnh
    def _process_commands(self) -> None:
        while True:
            try:
                cmd = self._commands.get_nowait()
            except queue.Empty:
                return
            try:
                self._apply(cmd)
            except Exception as e:  # lệnh lỗi không được làm dừng UAV node
                log.exception("Lỗi xử lý lệnh %s", cmd.get("type"))
                self._emit_error(f"Lỗi lệnh '{cmd.get('type')}': {e}")

    def _apply(self, cmd: dict) -> None:
        t = cmd.get("type")
        if t == "start_session":
            self._start_session(cmd)
        elif t == "stop_session":
            self._close_session("completed")
        elif t == "play" and self.source:
            self.source.play()
        elif t == "pause" and self.source:
            self.source.pause()
        elif t == "set_params":
            self._set_params(cmd)
        elif t == "mark_priority" and self.pipeline:
            self.pipeline.tracker.mark_priority(int(cmd["track_id"]), bool(cmd.get("value", True)))
        self._send_status(force=True)

    def _set_params(self, cmd: dict) -> None:
        if self.detector:
            self.detector.set_thresholds(cmd.get("conf_threshold"), cmd.get("iou_threshold"))
        if "preprocessing" in cmd:
            self.preprocess_cfg = PreprocessConfig.from_dict(cmd["preprocessing"])
            if self.pipeline:
                self.pipeline.preprocessor.update(self.preprocess_cfg)
        if "frame_skip" in cmd:
            self.frame_skip = max(1, min(int(cmd["frame_skip"]), 10))

    def _start_session(self, cmd: dict) -> None:
        self._close_session("completed", notify=self.session_id is not None)
        s = self.settings
        source = str(cmd.get("video_source") or s.video_source)
        backend = cmd.get("detector_backend") or s.detector_backend
        conf = float(cmd.get("conf_threshold", s.conf_threshold))
        iou = float(cmd.get("iou_threshold", s.iou_threshold))
        if "preprocessing" in cmd:
            self.preprocess_cfg = PreprocessConfig.from_dict(cmd["preprocessing"])
        self.frame_skip = max(1, int(cmd.get("frame_skip", self.frame_skip)))

        vs = VideoSource(source, loop=bool(cmd.get("loop", s.loop_video)), realtime=True)
        try:
            vs.open()
        except VideoSourceError as e:
            self._emit_error(str(e), session_id=cmd.get("session_id"), fatal=True)
            return
        try:
            detector, warnings = create_detector(backend, cmd.get("model_path") or s.model_path, conf, iou,
                                                 int(cmd.get("imgsz", s.imgsz)), cmd.get("device") or s.device,
                                                 bool(cmd.get("half", s.half)), video_path=source)
        except DetectorUnavailable as e:
            vs.close()
            self._emit_error(f"Không khởi tạo được detector: {e}", session_id=cmd.get("session_id"), fatal=True)
            return

        detector.warmup((vs.height or 480, vs.width or 640, 3))
        self.telemetry = telemetry_for_source(source, s)
        tracker = ByteTracker(s.track_high_thresh, s.track_low_thresh, s.track_match_iou,
                              s.track_max_lost, s.track_min_hits)
        self.detector = detector
        self.pipeline = RescuePipeline(detector, Preprocessor(self.preprocess_cfg), tracker,
                                       hfov_deg=float(cmd.get("camera_hfov_deg", s.camera_hfov_deg)))
        self.source = vs
        self.session_id = cmd.get("session_id")
        self._best_conf_sent.clear()
        info = detector.info()
        self.send({"type": "session_started", "session_id": self.session_id, "node_id": self.node_id,
                   "detector": info.__dict__, "warnings": warnings, "video": vs.status(),
                   "telemetry_source": self.telemetry.name, "telemetry_simulated": self.telemetry.is_simulated,
                   "flight_path": self.telemetry.path_preview()})

    def _close_session(self, status: str, notify: bool = True) -> None:
        if self.session_id is None and self.source is None:
            return
        stats = self.pipeline.stats.snapshot() if self.pipeline else {}
        if self.source:
            self.source.close()
        sid = self.session_id
        self.source = None
        self.pipeline = None
        self.session_id = None
        if notify and sid is not None:
            self.send({"type": "session_ended", "session_id": sid, "status": status, "stats": stats,
                       "detector": self.detector.info().__dict__ if self.detector else None})

    def _emit_error(self, message: str, session_id=None, fatal: bool = False) -> None:
        self.last_error = message
        self.send({"type": "error", "message": message, "session_id": session_id, "fatal": fatal})

    # ------------------------------------------------------------- vòng lặp
    def _loop(self) -> None:
        while self._running.is_set():
            self._process_commands()
            if not self.source or not self.pipeline:
                self._send_status()
                time.sleep(0.05)
                continue
            packet = self.source.read()
            if packet is None:
                if self.source.state in (SourceState.ENDED, SourceState.ERROR):
                    if self.source.state == SourceState.ERROR:
                        self._emit_error(self.source.error or "Lỗi nguồn video", self.session_id)
                    self._send_status(force=True)
                    self._close_session("completed" if self.source.state == SourceState.ENDED else "aborted")
                else:
                    time.sleep(0.03)  # đang tạm dừng
                    self._send_status()
                continue
            if packet.index % self.frame_skip != 0:
                continue
            try:
                pose = self.telemetry.pose_at(packet.index, packet.video_time_s)
                result = self.pipeline.process(packet.frame, packet.index, pose)
                self._publish_result(result)
            except Exception as e:
                log.exception("Lỗi xử lý frame")
                self._emit_error(f"Lỗi xử lý frame {packet.index}: {e}", self.session_id)
                time.sleep(0.2)
            self._send_status()

    def _publish_result(self, r: FrameResult) -> None:
        crops = {}
        for v in r.victims:
            t = v.track
            prev = self._best_conf_sent.get(t.track_id, 0.0)
            # Gửi ảnh crop khi có nạn nhân mới hoặc confidence tốt hơn rõ rệt
            if t.just_confirmed or t.confidence > prev + 0.05:
                crop = self._crop(r, t.bbox)
                if crop is not None:
                    crops[str(t.track_id)] = crop
                    self._best_conf_sent[t.track_id] = t.confidence
        self.send({"type": "detections", "session_id": self.session_id, "frame_index": r.frame_index,
                   "ts": r.timestamp, "pose": r.pose.to_dict(), "image_size": list(r.image_size),
                   "victims": [v.to_dict() for v in r.victims], "new_track_ids": r.new_track_ids,
                   "num_raw_detections": len(r.detections), "timings_ms": r.timings_ms, "crops": crops})
        now = time.monotonic()
        if r.annotated is not None and now - self._last_frame_sent >= 1.0 / self.settings.stream_max_fps:
            self._last_frame_sent = now
            jpg = encode_jpeg_bytes(r.annotated, self.stream_quality)
            if jpg:
                self.send({"type": "frame", "session_id": self.session_id, "frame_index": r.frame_index, "jpeg": jpg})

    def _crop(self, r: FrameResult, bbox) -> str | None:
        img = r.annotated
        if img is None:
            return None
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [int(round(c)) for c in bbox]
        pad = max(10, int(0.4 * max(x2 - x1, y2 - y1)))
        x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        crop = img[y1:y2, x1:x2]
        if crop.shape[0] < 120:  # phóng to ảnh nhỏ để dễ quan sát
            s = 120 / crop.shape[0]
            crop = cv2.resize(crop, (int(crop.shape[1] * s), 120), interpolation=cv2.INTER_NEAREST)
        return encode_jpeg(crop, 85)

    def status(self) -> dict:
        return {"node_id": self.node_id, "session_id": self.session_id,
                "video": self.source.status() if self.source else None,
                "detector": self.detector.info().__dict__ if self.detector else None,
                "perf": self.pipeline.stats.snapshot() if self.pipeline else None,
                "conf_threshold": self.detector.conf_threshold if self.detector else self.settings.conf_threshold,
                "iou_threshold": self.detector.iou_threshold if self.detector else self.settings.iou_threshold,
                "preprocessing": self.preprocess_cfg.to_dict(), "frame_skip": self.frame_skip,
                "last_error": self.last_error}

    def _send_status(self, force: bool = False) -> None:
        now = time.monotonic()
        if force or now - self._last_status >= 0.5:
            self._last_status = now
            self.send({"type": "status", **self.status()})
