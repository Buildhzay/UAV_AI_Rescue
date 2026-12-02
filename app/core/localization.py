"""
Module 5 — GPS and Victim Localization.

Phân biệt rõ 3 loại tọa độ:
  * UAV position      — vị trí máy bay (GPS của UAV, hoặc mô phỏng).
  * Estimated victim  — vị trí nạn nhân ƯỚC LƯỢNG bằng phép chiếu tia camera
                        xuống mặt đất, kèm bán kính sai số (m).
  * Verified victim   — vị trí đã được người vận hành / đội cứu hộ xác minh.

Phương pháp ước lượng (ground projection, giả định mặt đất phẳng):
  1. Từ pixel (u, v) và thông số nội camera (FOV → tiêu cự fx, fy) dựng tia
     trong hệ camera.
  2. Xoay tia theo hướng camera = heading UAV + gimbal yaw, gimbal pitch.
  3. Giao tia với mặt phẳng đất ở độ cao -altitude (AGL) → độ lệch Đông/Bắc (m).
  4. Đổi độ lệch mét → độ lệch lat/lon (xấp xỉ cầu, đủ chính xác cho < vài km).

Nếu thiếu thông tin camera, hệ thống KHÔNG lấy GPS UAV làm vị trí nạn nhân
chính xác; thay vào đó trả về phương pháp "uav_footprint" với bán kính sai số
bằng nửa đường chéo vùng ảnh phủ mặt đất.

Hạn chế đã biết: mặt đất không phẳng, sai số độ cao/la bàn/gimbal, méo ống kính
chưa hiệu chỉnh. Có thể mở rộng: camera calibration (ma trận K + hệ số méo),
DEM địa hình, IMU đồng bộ thời gian.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

EARTH_RADIUS_M = 6_371_000.0


# ----------------------------------------------------------- hình học địa lý
def offset_latlon(lat: float, lon: float, east_m: float, north_m: float) -> tuple[float, float]:
    """Dịch một điểm lat/lon đi east_m (Đông) và north_m (Bắc) mét."""
    dlat = north_m / EARTH_RADIUS_M
    dlon = east_m / (EARTH_RADIUS_M * math.cos(math.radians(lat)))
    return lat + math.degrees(dlat), lon + math.degrees(dlon)


def latlon_to_local(lat0: float, lon0: float, lat: float, lon: float) -> tuple[float, float]:
    """Đổi lat/lon sang (east, north) mét so với gốc (lat0, lon0)."""
    north = math.radians(lat - lat0) * EARTH_RADIUS_M
    east = math.radians(lon - lon0) * EARTH_RADIUS_M * math.cos(math.radians(lat0))
    return east, north


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


# -------------------------------------------------------------- dữ liệu vào
@dataclass
class UAVPose:
    lat: float
    lon: float
    altitude_m: float               # độ cao so với mặt đất (AGL)
    heading_deg: float = 0.0        # 0 = Bắc, 90 = Đông (theo chiều kim đồng hồ)
    gimbal_pitch_deg: float = -90.0  # -90 = camera nhìn thẳng xuống (nadir)
    gimbal_yaw_deg: float = 0.0     # lệch so với heading
    timestamp: float = 0.0
    speed_mps: float = 0.0
    battery_pct: float = 100.0
    is_simulated: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CameraModel:
    image_width: int
    image_height: int
    hfov_deg: float = 70.0
    vfov_deg: float | None = None  # None → suy ra từ tỉ lệ ảnh (pixel vuông)

    @property
    def fx(self) -> float:
        return (self.image_width / 2) / math.tan(math.radians(self.hfov_deg) / 2)

    @property
    def fy(self) -> float:
        if self.vfov_deg:
            return (self.image_height / 2) / math.tan(math.radians(self.vfov_deg) / 2)
        return self.fx

    @property
    def cx(self) -> float:
        return self.image_width / 2

    @property
    def cy(self) -> float:
        return self.image_height / 2


@dataclass
class LocationEstimate:
    lat: float
    lon: float
    uncertainty_m: float
    method: str            # "ground_projection" | "uav_footprint"
    east_m: float = 0.0    # độ lệch so với điểm ngay dưới UAV
    north_m: float = 0.0
    ground_distance_m: float = 0.0
    is_simulated: bool = True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["lat"] = round(self.lat, 7)
        d["lon"] = round(self.lon, 7)
        d["uncertainty_m"] = round(self.uncertainty_m, 2)
        return d


# ---------------------------------------------------- chiếu tia xuống mặt đất
def _camera_axes(heading_deg: float, pitch_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Trả về 3 vector đơn vị trong hệ ENU (Đông, Bắc, Lên):
    forward (trục quang học), right (phải ảnh), down (xuống ảnh).
    """
    psi, th = math.radians(heading_deg), math.radians(pitch_deg)
    forward = np.array([math.sin(psi) * math.cos(th), math.cos(psi) * math.cos(th), math.sin(th)])
    right = np.array([math.cos(psi), -math.sin(psi), 0.0])
    down = np.cross(forward, right)
    return forward, right, down


@dataclass
class LocalizationErrorModel:
    """Các nguồn sai số dùng để ước tính bán kính tin cậy (1-sigma, xấp xỉ)."""
    gps_error_m: float = 3.0      # GPS dân dụng của UAV
    altitude_error_m: float = 1.5  # sai số độ cao (barometer)
    angle_error_deg: float = 2.0   # la bàn + gimbal + đồng bộ thời gian


class VictimLocalizer:
    def __init__(self, error_model: LocalizationErrorModel | None = None):
        self.err = error_model or LocalizationErrorModel()

    def pixel_to_ground(self, u: float, v: float, pose: UAVPose, cam: CameraModel) -> LocationEstimate | None:
        """Chiếu pixel (u, v) xuống mặt đất. Trả None nếu tia không chạm đất (trên đường chân trời)."""
        if pose.altitude_m <= 0:
            return None
        f, r, d = _camera_axes(pose.heading_deg + pose.gimbal_yaw_deg, pose.gimbal_pitch_deg)
        ray = f + ((u - cam.cx) / cam.fx) * r + ((v - cam.cy) / cam.fy) * d
        if ray[2] >= -1e-6:
            return None
        t = -pose.altitude_m / ray[2]
        east, north = float(t * ray[0]), float(t * ray[1])
        dist = math.hypot(east, north)
        # Giới hạn hợp lý: quá xa (gần chân trời) → sai số rất lớn, không tin cậy
        if dist > 50 * pose.altitude_m:
            return None
        lat, lon = offset_latlon(pose.lat, pose.lon, east, north)
        slant = math.sqrt(dist ** 2 + pose.altitude_m ** 2)
        # Sai số do góc tăng theo khoảng cách nghiêng và độ xiên của tia
        incidence = pose.altitude_m / slant  # cos góc tới
        angle_term = slant * math.radians(self.err.angle_error_deg) / max(incidence, 0.1)
        alt_term = self.err.altitude_error_m * dist / pose.altitude_m
        sigma = math.sqrt(self.err.gps_error_m ** 2 + angle_term ** 2 + alt_term ** 2)
        return LocationEstimate(lat, lon, sigma, "ground_projection", east, north, dist, pose.is_simulated)

    def ground_to_pixel(self, lat: float, lon: float, pose: UAVPose, cam: CameraModel) -> tuple[float, float] | None:
        """Phép ngược: điểm mặt đất → pixel (dùng cho mô phỏng & kiểm thử)."""
        east, north = latlon_to_local(pose.lat, pose.lon, lat, lon)
        vec = np.array([east, north, -pose.altitude_m])
        f, r, d = _camera_axes(pose.heading_deg + pose.gimbal_yaw_deg, pose.gimbal_pitch_deg)
        z = float(vec @ f)
        if z <= 0:
            return None
        u = cam.cx + cam.fx * float(vec @ r) / z
        v = cam.cy + cam.fy * float(vec @ d) / z
        return u, v

    def footprint_radius_m(self, pose: UAVPose, cam: CameraModel) -> float:
        """Nửa đường chéo vùng phủ mặt đất khi nhìn thẳng xuống."""
        half_w = pose.altitude_m * math.tan(math.radians(cam.hfov_deg) / 2)
        half_h = half_w * cam.image_height / cam.image_width
        return math.hypot(half_w, half_h)

    def estimate(self, bbox: list[float] | np.ndarray, pose: UAVPose, cam: CameraModel | None) -> LocationEstimate:
        """
        Ước lượng vị trí nạn nhân từ bounding box.
        - Camera gần thẳng đứng (pitch < -70°): dùng tâm box.
        - Camera xiên: dùng điểm giữa cạnh dưới (chân người chạm đất).
        """
        if cam is None:
            return LocationEstimate(pose.lat, pose.lon, 100.0, "uav_footprint", is_simulated=pose.is_simulated)
        x1, y1, x2, y2 = [float(v) for v in bbox]
        u = (x1 + x2) / 2
        v = (y1 + y2) / 2 if pose.gimbal_pitch_deg < -70 else y2
        est = self.pixel_to_ground(u, v, pose, cam)
        if est is None:
            return LocationEstimate(pose.lat, pose.lon, self.footprint_radius_m(pose, cam),
                                    "uav_footprint", is_simulated=pose.is_simulated)
        return est


def fuse_estimates(estimates: list[LocationEstimate]) -> LocationEstimate | None:
    """
    Gộp nhiều ước lượng của cùng một nạn nhân (qua nhiều frame) bằng trung bình
    có trọng số nghịch đảo phương sai → vị trí ổn định hơn, sai số giảm dần.
    """
    valid = [e for e in estimates if e.method == "ground_projection"]
    if not valid:
        return estimates[-1] if estimates else None
    w = np.array([1 / max(e.uncertainty_m, 0.5) ** 2 for e in valid])
    lat = float(np.sum(w * [e.lat for e in valid]) / w.sum())
    lon = float(np.sum(w * [e.lon for e in valid]) / w.sum())
    # Sai số GPS của UAV có tương quan giữa các frame → không giảm theo √N vô hạn
    sigma = max(float(1 / math.sqrt(w.sum())), 2.0)
    return LocationEstimate(lat, lon, sigma, "ground_projection_fused", is_simulated=valid[-1].is_simulated)
