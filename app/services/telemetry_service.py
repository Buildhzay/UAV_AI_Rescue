"""
Telemetry Service — cung cấp vị trí/tư thế UAV (UAVPose) cho mỗi frame.

* `SimulatedFlight`: UAV MÔ PHỎNG bay theo quỹ đạo "luống cày" (lawnmower) —
  kiểu quét phổ biến trong tìm kiếm cứu nạn — quanh vị trí xuất phát cấu hình.
* `SidecarTelemetry`: đọc telemetry theo từng frame từ file đi kèm video
  (video mô phỏng tạo bởi scripts/make_demo_video.py có sẵn file này).
  Với UAV thật, có thể thay bằng lớp đọc MAVLink (pymavlink) / DJI SDK với
  cùng giao diện `pose_at(frame_index, video_time_s)`.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

from app.config import resolve_path
from app.core.localization import UAVPose, offset_latlon

log = logging.getLogger(__name__)


class TelemetryProvider:
    is_simulated = True
    name = "base"

    def pose_at(self, frame_index: int, video_time_s: float) -> UAVPose:  # pragma: no cover
        raise NotImplementedError

    def path_preview(self, n: int = 200) -> list[tuple[float, float]]:
        return []


class SimulatedFlight(TelemetryProvider):
    name = "simulated_lawnmower"

    def __init__(self, start_lat: float, start_lon: float, altitude_m: float = 35.0,
                 speed_mps: float = 5.0, leg_length_m: float = 120.0, leg_spacing_m: float = 30.0,
                 legs: int = 4, gimbal_pitch_deg: float = -90.0, battery_drain_pct_per_min: float = 2.5):
        self.start_lat, self.start_lon = start_lat, start_lon
        self.altitude_m = altitude_m
        self.speed_mps = max(speed_mps, 0.1)
        self.gimbal_pitch_deg = gimbal_pitch_deg
        self.battery_drain = battery_drain_pct_per_min
        # Các điểm mốc trong hệ (east, north) mét: đi Đông → lên Bắc → đi Tây → ...
        pts = [(0.0, 0.0)]
        for i in range(legs):
            x_end = leg_length_m if i % 2 == 0 else 0.0
            pts.append((x_end, i * leg_spacing_m))
            if i < legs - 1:
                pts.append((x_end, (i + 1) * leg_spacing_m))
        pts.append((0.0, 0.0))  # quay về điểm xuất phát (vòng khép kín → lặp được)
        self.waypoints = pts
        self.seg_len = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
        self.total_len = sum(self.seg_len)

    def _point_at(self, s: float) -> tuple[float, float]:
        s = s % self.total_len
        for i, L in enumerate(self.seg_len):
            if s <= L or i == len(self.seg_len) - 1:
                (x0, y0), (x1, y1) = self.waypoints[i], self.waypoints[i + 1]
                r = 0 if L == 0 else min(s / L, 1.0)
                return x0 + (x1 - x0) * r, y0 + (y1 - y0) * r
            s -= L
        return self.waypoints[0]

    def local_pose(self, t: float) -> tuple[float, float, float]:
        """(east, north, heading) tại thời điểm t giây. Heading được làm mượt ở góc cua."""
        s = t * self.speed_mps
        e, n = self._point_at(s)
        d = 8.0
        (ea, na), (eb, nb) = self._point_at(s - d), self._point_at(s + d)
        heading = math.degrees(math.atan2(eb - ea, nb - na)) % 360
        return e, n, heading

    def pose_at(self, frame_index: int, video_time_s: float) -> UAVPose:
        e, n, hdg = self.local_pose(video_time_s)
        lat, lon = offset_latlon(self.start_lat, self.start_lon, e, n)
        battery = max(15.0, 100.0 - self.battery_drain * video_time_s / 60.0)
        return UAVPose(lat, lon, self.altitude_m, hdg, self.gimbal_pitch_deg, 0.0,
                       timestamp=video_time_s, speed_mps=self.speed_mps, battery_pct=battery, is_simulated=True)

    def path_preview(self, n: int = 200) -> list[tuple[float, float]]:
        out = []
        for i in range(n + 1):
            e, nn = self._point_at(self.total_len * i / n)
            out.append(offset_latlon(self.start_lat, self.start_lon, e, nn))
        return out


class SidecarTelemetry(TelemetryProvider):
    """Telemetry ghi sẵn theo frame (key "poses" trong file .gt.json / .telemetry.json)."""
    name = "sidecar"

    def __init__(self, path: str | Path):
        p = resolve_path(str(path))
        data = json.loads(p.read_text(encoding="utf-8"))
        self.poses = {int(k): v for k, v in data["poses"].items()}
        self.is_simulated = bool(data.get("meta", {}).get("is_simulated", True))
        self.meta = data.get("meta", {})
        self._last = max(self.poses) if self.poses else 0

    def pose_at(self, frame_index: int, video_time_s: float) -> UAVPose:
        idx = min(max(frame_index, 0), self._last)
        while idx not in self.poses and idx > 0:
            idx -= 1
        p = self.poses.get(idx)
        if p is None:
            raise KeyError("Telemetry rỗng")
        return UAVPose(p["lat"], p["lon"], p["alt"], p["heading"], p.get("pitch", -90.0), p.get("gimbal_yaw", 0.0),
                       timestamp=video_time_s, speed_mps=p.get("speed", 0.0),
                       battery_pct=p.get("battery", 100.0), is_simulated=self.is_simulated)

    def path_preview(self, n: int = 200) -> list[tuple[float, float]]:
        keys = sorted(self.poses)
        if not keys:
            return []
        step = max(1, len(keys) // n)
        return [(self.poses[k]["lat"], self.poses[k]["lon"]) for k in keys[::step]]


def telemetry_for_source(video_source: str, settings) -> TelemetryProvider:
    """Nếu video có file telemetry đi kèm → dùng nó; nếu không → UAV mô phỏng."""
    if "://" not in str(video_source) and not str(video_source).isdigit():
        p = resolve_path(str(video_source))
        for cand in (p.with_suffix(".gt.json"), p.with_suffix(".telemetry.json")):
            if cand.exists():
                try:
                    data = json.loads(cand.read_text(encoding="utf-8"))
                    if data.get("poses"):
                        return SidecarTelemetry(cand)
                except (json.JSONDecodeError, KeyError) as exc:
                    log.warning("Không đọc được sidecar telemetry %s: %s", cand, exc)
    return SimulatedFlight(settings.uav_start_lat, settings.uav_start_lon, settings.uav_altitude_m,
                           settings.uav_speed_mps, gimbal_pitch_deg=settings.gimbal_pitch_deg)
