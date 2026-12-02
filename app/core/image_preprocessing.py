"""
Module 2 — Image Preprocessing (OpenCV).

Mỗi bộ lọc đều bật/tắt được và có thông số riêng. Giá trị mặc định được chọn
NHẸ để không làm mất đặc điểm của người (YOLO đã được huấn luyện trên ảnh tự
nhiên; lọc quá mạnh thường làm GIẢM độ chính xác).

Thứ tự xử lý: resize → khử nhiễu → độ sáng/tương phản → gamma → CLAHE → làm nét.
Tất cả thao tác giữ ảnh ở định dạng BGR uint8 (chuẩn của OpenCV).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, fields

import cv2
import numpy as np


@dataclass
class PreprocessConfig:
    # Resize: giới hạn cạnh dài nhất (0 = giữ nguyên). Giảm kích thước giúp tăng FPS.
    resize_enabled: bool = False
    max_side: int = 960

    # Khử nhiễu: "gaussian" (nhanh), "bilateral" (giữ biên), "nlm" (chậm, mạnh)
    denoise_enabled: bool = False
    denoise_method: str = "gaussian"
    denoise_strength: int = 3  # kernel size (lẻ) hoặc h cho NLM

    # Độ sáng / tương phản: out = alpha * in + beta
    brightness_contrast_enabled: bool = False
    contrast_alpha: float = 1.1   # 1.0 = giữ nguyên; giới hạn [0.5, 2.0]
    brightness_beta: int = 10     # giới hạn [-100, 100]

    # Gamma: <1 làm sáng vùng tối (hữu ích khi trời tối/khói), >1 làm tối
    gamma_enabled: bool = False
    gamma: float = 0.8

    # CLAHE trên kênh L (LAB) — tăng tương phản cục bộ, tốt cho ảnh mù/sương/khói
    clahe_enabled: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8

    # Làm nét nhẹ (unsharp mask)
    sharpen_enabled: bool = False
    sharpen_amount: float = 0.5

    @classmethod
    def from_dict(cls, data: dict | None) -> "PreprocessConfig":
        cfg = cls()
        if data:
            valid = {f.name for f in fields(cls)}
            for k, v in data.items():
                if k in valid:
                    setattr(cfg, k, v)
        cfg.clamp()
        return cfg

    def clamp(self) -> None:
        """Giới hạn thông số trong vùng an toàn — tránh lọc quá mạnh."""
        self.max_side = int(max(160, min(int(self.max_side), 3840)))
        self.denoise_strength = int(max(1, min(int(self.denoise_strength), 15)))
        self.contrast_alpha = float(max(0.5, min(float(self.contrast_alpha), 2.0)))
        self.brightness_beta = int(max(-100, min(int(self.brightness_beta), 100)))
        self.gamma = float(max(0.3, min(float(self.gamma), 3.0)))
        self.clahe_clip_limit = float(max(0.5, min(float(self.clahe_clip_limit), 6.0)))
        self.clahe_tile_grid = int(max(2, min(int(self.clahe_tile_grid), 16)))
        self.sharpen_amount = float(max(0.0, min(float(self.sharpen_amount), 2.0)))
        if self.denoise_method not in ("gaussian", "bilateral", "nlm"):
            self.denoise_method = "gaussian"

    def to_dict(self) -> dict:
        return asdict(self)


class Preprocessor:
    def __init__(self, config: PreprocessConfig | None = None):
        self.config = config or PreprocessConfig()
        self._clahe = None
        self._clahe_key = None
        self._gamma_lut = None
        self._gamma_key = None
        self.last_ms: float = 0.0

    def update(self, config: PreprocessConfig) -> None:
        config.clamp()
        self.config = config

    # Các hàm cache để không tạo lại đối tượng mỗi frame (tối ưu tốc độ)
    def _get_clahe(self):
        key = (self.config.clahe_clip_limit, self.config.clahe_tile_grid)
        if self._clahe is None or key != self._clahe_key:
            g = self.config.clahe_tile_grid
            self._clahe = cv2.createCLAHE(clipLimit=self.config.clahe_clip_limit, tileGridSize=(g, g))
            self._clahe_key = key
        return self._clahe

    def _get_gamma_lut(self) -> np.ndarray:
        if self._gamma_lut is None or self._gamma_key != self.config.gamma:
            inv = 1.0 / self.config.gamma
            self._gamma_lut = np.array([((i / 255.0) ** inv) * 255 for i in range(256)]).clip(0, 255).astype(np.uint8)
            self._gamma_key = self.config.gamma
        return self._gamma_lut

    def process(self, frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.size == 0:
            raise ValueError("Frame rỗng")
        t0 = time.perf_counter()
        img = frame
        if img.ndim == 2:  # ảnh xám/thermal → BGR để thống nhất pipeline
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        c = self.config

        if c.resize_enabled:
            img = resize_max_side(img, c.max_side)

        if c.denoise_enabled:
            k = c.denoise_strength | 1  # kernel phải lẻ
            if c.denoise_method == "gaussian":
                img = cv2.GaussianBlur(img, (k, k), 0)
            elif c.denoise_method == "bilateral":
                img = cv2.bilateralFilter(img, d=k, sigmaColor=40, sigmaSpace=40)
            else:
                img = cv2.fastNlMeansDenoisingColored(img, None, c.denoise_strength, c.denoise_strength, 7, 21)

        if c.brightness_contrast_enabled:
            img = cv2.convertScaleAbs(img, alpha=c.contrast_alpha, beta=c.brightness_beta)

        if c.gamma_enabled and abs(c.gamma - 1.0) > 1e-3:
            img = cv2.LUT(img, self._get_gamma_lut())

        if c.clahe_enabled:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l = self._get_clahe().apply(l)
            img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

        if c.sharpen_enabled and c.sharpen_amount > 0:
            blur = cv2.GaussianBlur(img, (0, 0), 1.2)
            img = cv2.addWeighted(img, 1 + c.sharpen_amount, blur, -c.sharpen_amount, 0)

        self.last_ms = (time.perf_counter() - t0) * 1000
        return img


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    longest = max(h, w)
    if max_side <= 0 or longest <= max_side:
        return img
    scale = max_side / longest
    return cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
