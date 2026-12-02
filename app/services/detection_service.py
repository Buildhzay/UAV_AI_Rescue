"""
Detection Service — phía TRUNG TÂM CHỈ HUY.

Nhận thông điệp từ UAV Node (cùng tiến trình hoặc qua WebSocket), sau đó:
  * Quản lý phiên trinh sát (Bước 1 & 12).
  * Ghép track_id → victim_id, CHỐNG TRÙNG LẶP: khi UAV quay lại khu vực cũ,
    tracker sẽ tạo ID mới cho cùng một người; nếu vị trí ước lượng nằm trong
    bán kính sai số của một nạn nhân đã biết (và nạn nhân đó không đang được
    theo dõi), hệ thống gộp vào nạn nhân cũ thay vì tạo bản ghi mới.
  * Hợp nhất nhiều ước lượng vị trí → vị trí ổn định hơn.
  * Lưu CSDL có lấy mẫu (không ghi mọi frame), lưu ảnh chụp nạn nhân.
  * Phát sự kiện / cảnh báo tới giao diện (Bước 8 & 9).
"""
from __future__ import annotations

import base64
import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

from app.config import PROJECT_ROOT, Settings
from app.core.localization import LocationEstimate, fuse_estimates, haversine_m
from app.database.repository import Repository
from app.protocol import jpeg_to_bytes
from app.services.events import EventBus

log = logging.getLogger("detection_service")


class DetectionService:
    def __init__(self, repo: Repository, bus: EventBus, settings: Settings):
        self.repo = repo
        self.bus = bus
        self.settings = settings
        self.send_command: Callable[[dict], bool] = lambda cmd: False  # gắn bởi node link
        self.node_mode = "local"
        self._lock = threading.RLock()

        self.active_session_id: int | None = None
        self.node_status: dict = {}
        self.node_connected = False
        self.last_node_message = 0.0
        self.latest_pose: dict | None = None
        self.flight_path: list = []
        self.session_warnings: list[str] = []
        self.latest_jpeg: bytes | None = None
        self.frame_seq = 0
        self.live_victims: dict[int, dict] = {}  # victim_id → thông tin hiển thị trực tiếp
        self._reset_tracking_state()
        self._last_ui_push = 0.0
        self._last_progress_save = 0.0

    def _reset_tracking_state(self) -> None:
        self.track_to_victim: dict[int, int] = {}
        self.track_last_seen: dict[int, float] = {}
        self.victim_estimates: dict[int, deque] = {}
        self.victim_last_log: dict[int, float] = {}
        self.last_telemetry_log = 0.0
        self.live_victims = {}
        # "Đồng hồ phiên" tính theo thời gian VIDEO (không phải giờ hệ thống) để logic
        # chống trùng / lấy mẫu không phụ thuộc tốc độ xử lý của máy.
        self.session_clock = 0.0
        self._last_video_t: float | None = None

    # ============================================================== phiên
    def start_session(self, name: str | None = None, **params) -> dict:
        with self._lock:
            if self.active_session_id is not None:
                self.stop_session()
            s = self.settings
            source = str(params.get("video_source") or s.video_source)
            sid = self.repo.create_session(
                name or time.strftime("Trinh sát %d/%m %H:%M"), source,
                params.get("detector_backend") or s.detector_backend, "pending", "pending",
                s.uav_start_lat, s.uav_start_lon, True, params.get("notes"))
            self.active_session_id = sid
            self._reset_tracking_state()
            self.session_warnings = []
            self.flight_path = []
            delivered = self.send_command({"type": "start_session", "session_id": sid, **params,
                                           "video_source": source})
            if not delivered:
                self.session_warnings.append("UAV chưa kết nối — lệnh khởi động sẽ được gửi khi UAV kết nối")
            self.bus.publish("session", {"action": "started", "session_id": sid},
                             "info", f"Bắt đầu phiên trinh sát #{sid}")
            return self.repo.get_session(sid)

    def stop_session(self, status: str = "completed") -> dict | None:
        with self._lock:
            sid = self.active_session_id
            if sid is None:
                return None
            self.send_command({"type": "stop_session"})
            perf = (self.node_status or {}).get("perf") or {}
            self._finalize_session(sid, status, perf)
            return self.repo.get_session(sid)

    def _finalize_session(self, sid: int, status: str, perf: dict) -> None:
        lat = perf.get("latency_ms", {}) if perf else {}
        self.repo.end_session(sid, status, perf.get("frames", 0) if perf else 0,
                              perf.get("fps") if perf else None, lat.get("total") if lat else None)
        if perf and perf.get("frames"):
            det = (self.node_status or {}).get("detector") or {}
            self.repo.add_performance(
                "runtime", session_id=sid, backend=det.get("backend"), model_name=det.get("model_name"),
                device=det.get("device"), frames=perf.get("frames"), fps=perf.get("fps"),
                latency_mean_ms=lat.get("total"), latency_p95_ms=lat.get("total_p95"),
                preprocess_ms=lat.get("preprocess"), inference_ms=lat.get("inference"),
                tracking_ms=lat.get("tracking"), notes="Đo trong phiên vận hành thực tế (bao gồm vẽ overlay)")
        if self.active_session_id == sid:
            self.active_session_id = None
            self.live_victims = {}
        self.bus.publish("session", {"action": "ended", "session_id": sid, "status": status},
                         "info", f"Kết thúc phiên #{sid} ({status})")

    # =========================================================== ingest
    def ingest(self, msg: dict) -> None:
        """Điểm vào duy nhất cho mọi thông điệp từ UAV Node."""
        self.last_node_message = time.time()
        t = msg.get("type")
        try:
            if t == "status":
                self.node_status = {k: v for k, v in msg.items() if k != "type"}
            elif t == "frame":
                if msg.get("session_id") == self.active_session_id:
                    data = jpeg_to_bytes(msg.get("jpeg"))  # bytes (mới/local) hoặc base64 (cũ)
                    if data:
                        self.latest_jpeg = data
                        self.frame_seq += 1
            elif t == "detections":
                if msg.get("session_id") == self.active_session_id and self.active_session_id is not None:
                    self._on_detections(msg)
            elif t == "session_started":
                self._on_session_started(msg)
            elif t == "session_ended":
                sid = msg.get("session_id")
                if sid is not None and sid == self.active_session_id:
                    self._finalize_session(sid, msg.get("status", "completed"), msg.get("stats") or {})
            elif t == "error":
                self.bus.publish("error", msg, "critical" if msg.get("fatal") else "warning", msg.get("message"))
                if msg.get("fatal") and msg.get("session_id") == self.active_session_id and self.active_session_id:
                    self._finalize_session(self.active_session_id, "aborted", {})
            elif t == "hello":
                self.node_status.update({"node_id": msg.get("node_id")})
        except Exception:
            log.exception("Lỗi xử lý thông điệp %s", t)

    def _on_session_started(self, msg: dict) -> None:
        sid = msg.get("session_id")
        if sid != self.active_session_id or sid is None:
            return
        det = msg.get("detector") or {}
        self.repo.update_session_meta(sid, detector_backend=det.get("backend"), model_name=det.get("model_name"),
                                      telemetry_source=msg.get("telemetry_source"),
                                      is_simulated=int(bool(msg.get("telemetry_simulated", True))))
        self.flight_path = msg.get("flight_path") or []
        self.session_warnings = [w for w in (msg.get("warnings") or []) if w]
        for w in self.session_warnings:
            self.bus.publish("warning", {"message": w}, "warning", w)
        if det.get("warning") and det["warning"] not in self.session_warnings:
            self.session_warnings.append(det["warning"])
            self.bus.publish("warning", {"message": det["warning"]}, "warning", det["warning"])

    def _advance_clock(self, video_t: float) -> float:
        """Tăng đồng hồ phiên theo thời gian video; xử lý trường hợp video lặp lại (thời gian giảm)."""
        if self._last_video_t is None:
            dt = 0.0
        else:
            dt = video_t - self._last_video_t
            if dt < 0 or dt > 5:  # video quay lại đầu / nhảy cóc
                dt = 0.1
        self._last_video_t = video_t
        self.session_clock += dt
        return self.session_clock

    def _on_detections(self, msg: dict) -> None:
        sid = self.active_session_id
        wall = time.time()
        pose = msg["pose"]
        self.latest_pose = pose
        now = self._advance_clock(float(pose.get("timestamp") or 0.0))

        # Telemetry: lưu 1 lần/giây
        if now - self.last_telemetry_log >= 1.0 or self.last_telemetry_log == 0.0:
            self.last_telemetry_log = now
            self.repo.add_telemetry(sid, pose, self.link_quality())

        crops = msg.get("crops") or {}
        seen_victims = set()
        for v in msg.get("victims", []):
            tid = int(v["track_id"])
            loc = v.get("location") or {}
            est = LocationEstimate(loc.get("lat", pose["lat"]), loc.get("lon", pose["lon"]),
                                   loc.get("uncertainty_m", 50.0), loc.get("method", "uav_footprint"),
                                   is_simulated=bool(loc.get("is_simulated", True)))
            vid = self.track_to_victim.get(tid)
            if vid is None:
                vid = self._resolve_new_track(sid, tid, v["confidence"], est, now)
            self.track_last_seen[tid] = now
            seen_victims.add(vid)

            buf = self.victim_estimates.setdefault(vid, deque(maxlen=60))
            buf.append(est)
            fused = fuse_estimates(list(buf)) or est

            if now - self.victim_last_log.get(vid, float("-inf")) >= self.settings.detection_log_interval_s:
                self.victim_last_log[vid] = now
                self.repo.record_sighting(vid, v["confidence"], fused.lat, fused.lon, fused.uncertainty_m,
                                          fused.method, wall)
                self.repo.add_detection(sid, vid, msg["frame_index"], wall, v["confidence"], v["bbox"], pose,
                                        loc)
            if str(tid) in crops:
                self._save_snapshot(sid, vid, crops[str(tid)])

            self.live_victims[vid] = {"victim_id": vid, "track_id": tid, "bbox": v["bbox"],
                                      "confidence": v["confidence"], "priority_flag": v.get("priority", False),
                                      "est_lat": fused.lat, "est_lon": fused.lon,
                                      "uncertainty_m": round(fused.uncertainty_m, 1), "last_seen": wall}
        # Bỏ khỏi danh sách "đang thấy" nếu > 2 giây không xuất hiện
        self.live_victims = {k: x for k, x in self.live_victims.items() if wall - x["last_seen"] < 2.0}

        if wall - self._last_progress_save > 5:
            self._last_progress_save = wall
            perf = (self.node_status or {}).get("perf") or {}
            if perf:
                self.repo.update_session_progress(sid, perf.get("frames", 0), perf.get("fps", 0),
                                                  (perf.get("latency_ms") or {}).get("total", 0))
        if wall - self._last_ui_push >= 0.25:  # tối đa 4 lần/giây để giao diện không bị quá tải
            self._last_ui_push = wall
            self.bus.publish("detections", {"frame_index": msg["frame_index"], "pose": pose,
                                            "live": list(self.live_victims.values()),
                                            "timings_ms": msg.get("timings_ms"),
                                            "raw": msg.get("num_raw_detections", 0)})

    def _resolve_new_track(self, sid: int, tid: int, conf: float, est: LocationEstimate, now: float) -> int:
        """Track mới: gộp vào nạn nhân cũ nếu trùng vị trí, ngược lại tạo nạn nhân mới."""
        active_vids = {vid for t, vid in self.track_to_victim.items() if now - self.track_last_seen.get(t, 0) < 2.0}
        if est.method.startswith("ground_projection"):
            radius_deg = 30 / 111_000  # lọc thô ±30 m
            best, best_d = None, None
            for cand in self.repo.find_nearby_victims(sid, est.lat, est.lon, radius_deg):
                if cand["id"] in active_vids:
                    continue  # đang thấy cùng lúc → chắc chắn là người khác
                d = haversine_m(est.lat, est.lon, cand["est_lat"], cand["est_lon"])
                gate = max(6.0, 2.0 * max(est.uncertainty_m, cand.get("est_uncertainty_m") or 0))
                if d <= gate and (best_d is None or d < best_d):
                    best, best_d = cand, d
            if best is not None:
                self.track_to_victim[tid] = best["id"]
                self.bus.publish("victim_reacquired", {"victim_id": best["id"], "track_id": tid,
                                                       "distance_m": round(best_d, 1)})
                return best["id"]
        vid, _ = self.repo.upsert_victim(sid, tid, conf, est.lat, est.lon, est.uncertainty_m, est.method,
                                         est.is_simulated, time.time())
        self.track_to_victim[tid] = vid
        self.victim_last_log[vid] = float("-inf")  # ghi bản ghi detection đầu tiên ngay lập tức
        victim = self.repo.get_victim(vid)
        self.bus.publish("victim_new", victim, "critical",
                         f"Phát hiện nạn nhân mới #{vid} (track {tid}, độ tin cậy {conf:.0%})")
        return vid

    def _save_snapshot(self, sid: int, vid: int, jpeg_b64: str) -> None:
        try:
            folder = self.settings.data_dir / "snapshots" / f"s{sid}"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"v{vid}.jpg"
            path.write_bytes(base64.b64decode(jpeg_b64))
            try:
                rel = path.resolve().relative_to(PROJECT_ROOT).as_posix()
            except ValueError:
                rel = str(path)
            self.repo.update_victim(vid, snapshot_path=rel)
        except (OSError, ValueError) as e:
            log.warning("Không lưu được ảnh nạn nhân %s: %s", vid, e)

    # ======================================================== truy vấn
    def mark_priority(self, victim_id: int, value: bool) -> None:
        """Đánh dấu ưu tiên → báo cho UAV để vẽ box đỏ cho track tương ứng."""
        for tid, vid in self.track_to_victim.items():
            if vid == victim_id:
                self.send_command({"type": "mark_priority", "track_id": tid, "value": value})

    def link_quality(self) -> float:
        """Chất lượng liên kết ước tính từ độ trễ thông điệp gần nhất (100 = tốt)."""
        if not self.node_connected:
            return 0.0
        age = time.time() - self.last_node_message
        return float(max(0.0, min(100.0, 100 - max(0.0, age - 0.5) * 40)))

    def snapshot_path(self, victim_id: int) -> Path | None:
        v = self.repo.get_victim(victim_id)
        if not v or not v.get("snapshot_path"):
            return None
        p = Path(v["snapshot_path"])
        p = p if p.is_absolute() else PROJECT_ROOT / p
        return p if p.exists() else None

    def live_state(self) -> dict:
        age = time.time() - self.last_node_message if self.last_node_message else None
        return {
            "session_id": self.active_session_id,
            "node_mode": self.node_mode,
            "node_connected": self.node_connected,
            "link_quality": round(self.link_quality(), 1),
            "last_message_age_s": round(age, 2) if age is not None else None,
            "node": self.node_status,
            "pose": self.latest_pose,
            "live_victims": list(self.live_victims.values()),
            "warnings": self.session_warnings,
            "stats": self.repo.dashboard_stats(self.active_session_id) if self.active_session_id else None,
        }
