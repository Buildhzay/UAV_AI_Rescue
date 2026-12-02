"""
Cấu hình trung tâm của hệ thống UAV AI Rescue.

- Mọi giá trị đều có mặc định hợp lý để chạy demo ngay.
- Có thể ghi đè bằng biến môi trường hoặc file `.env` (xem `.env.example`).
- Không hardcode đường dẫn tuyệt đối: mọi đường dẫn tính từ thư mục gốc dự án.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Thư mục gốc dự án = thư mục cha của thư mục `app/`
PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:  # python-dotenv là tùy chọn: thiếu thì vẫn chạy với mặc định
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def resolve_path(p: str | Path) -> Path:
    """Đường dẫn tương đối được hiểu là tương đối so với thư mục gốc dự án."""
    path = Path(p)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


@dataclass
class Settings:
    # --- Server ---
    host: str = field(default_factory=lambda: _env("UAV_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("UAV_PORT", 8000))

    # --- Xác thực (để trống = tắt; xem app/security.py). KHÔNG ghi token vào source code ---
    api_token: str = field(default_factory=lambda: _env("UAV_API_TOKEN", ""), repr=False)
    node_token: str = field(default_factory=lambda: _env("UAV_NODE_TOKEN", ""), repr=False)

    # --- Thư mục dữ liệu ---
    data_dir: Path = field(default_factory=lambda: resolve_path(_env("UAV_DATA_DIR", "data")))
    models_dir: Path = field(default_factory=lambda: resolve_path(_env("UAV_MODELS_DIR", "models")))
    db_path: Path = field(default_factory=lambda: resolve_path(_env("UAV_DB_PATH", "data/uav_rescue.db")))

    # --- Nguồn video mặc định ---
    # "synthetic" = video mô phỏng có sẵn ground truth (tạo bằng scripts/make_demo_video.py)
    # Có thể là đường dẫn file, số webcam ("0") hoặc URL RTSP/HTTP của UAV.
    video_source: str = field(default_factory=lambda: _env("UAV_VIDEO_SOURCE", "data/videos/demo_flood_synthetic.mp4"))
    loop_video: bool = field(default_factory=lambda: _env_bool("UAV_LOOP_VIDEO", True))

    # --- AI detector ---
    # auto | yolo | onnx | hog | simulated
    detector_backend: str = field(default_factory=lambda: _env("UAV_DETECTOR", "auto"))
    model_path: str = field(default_factory=lambda: _env("UAV_MODEL_PATH", "models/yolov8n.pt"))
    conf_threshold: float = field(default_factory=lambda: _env_float("UAV_CONF", 0.35))
    iou_threshold: float = field(default_factory=lambda: _env_float("UAV_IOU", 0.5))
    imgsz: int = field(default_factory=lambda: _env_int("UAV_IMGSZ", 640))
    # auto | cpu | cuda | cuda:0 | mps
    device: str = field(default_factory=lambda: _env("UAV_DEVICE", "auto"))
    half: bool = field(default_factory=lambda: _env_bool("UAV_HALF", False))
    # Chỉ xử lý 1 trên N frame (giảm tải khi máy yếu). 1 = xử lý mọi frame.
    frame_skip: int = field(default_factory=lambda: _env_int("UAV_FRAME_SKIP", 1))

    # --- Tracking ---
    track_high_thresh: float = 0.45
    track_low_thresh: float = 0.15
    track_match_iou: float = 0.25
    track_max_lost: int = 30
    track_min_hits: int = 3

    # --- UAV mô phỏng (Huế, Việt Nam — tọa độ demo, KHÔNG phải dữ liệu thật) ---
    uav_start_lat: float = field(default_factory=lambda: _env_float("UAV_START_LAT", 16.4637))
    uav_start_lon: float = field(default_factory=lambda: _env_float("UAV_START_LON", 107.5909))
    uav_altitude_m: float = field(default_factory=lambda: _env_float("UAV_ALTITUDE", 35.0))
    uav_speed_mps: float = field(default_factory=lambda: _env_float("UAV_SPEED", 5.0))
    camera_hfov_deg: float = field(default_factory=lambda: _env_float("UAV_CAMERA_HFOV", 70.0))
    gimbal_pitch_deg: float = field(default_factory=lambda: _env_float("UAV_GIMBAL_PITCH", -90.0))

    # --- Truyền dữ liệu ---
    stream_jpeg_quality: int = 70
    stream_max_fps: float = 15.0
    # Lưu 1 bản ghi detection cho mỗi nạn nhân tối đa mỗi N giây (tránh phình DB)
    detection_log_interval_s: float = 1.0

    # --- Mô phỏng nhiệm vụ cứu hộ ---
    # 1.0 = thời gian thực; 0.2 = nhanh gấp 5 lần (tiện khi trình diễn)
    mission_time_scale: float = field(default_factory=lambda: _env_float("UAV_MISSION_TIME_SCALE", 0.2))

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.models_dir, self.data_dir / "videos",
                  self.data_dir / "snapshots", self.data_dir / "benchmarks"):
            d.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def to_public_dict(self) -> dict:
        """Dạng dict an toàn để trả về qua API (đường dẫn chuyển thành chuỗi)."""
        out = {}
        for k, v in asdict(self).items():
            if k in ("api_token", "node_token"):  # không bao giờ trả token ra ngoài
                v = "***" if v else ""
            out[k] = str(v) if isinstance(v, Path) else v
        return out


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_dirs()
    return _settings
