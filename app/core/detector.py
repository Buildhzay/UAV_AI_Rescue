"""
Module 3 — AI Human Detection.

Các backend phát hiện người (cùng một giao diện `BaseDetector.detect`):

| backend     | Mô tả                                                         |
|-------------|---------------------------------------------------------------|
| `yolo`      | YOLOv8 qua thư viện Ultralytics (.pt) — backend CHÍNH.        |
| `onnx`      | YOLOv8 đã export sang ONNX, chạy bằng ONNX Runtime.           |
| `hog`       | OpenCV HOG + SVM — DỰ PHÒNG khi chưa cài PyTorch. Độ chính xác |
|             | thấp, chỉ tốt với người đứng, góc nhìn ngang. KHÔNG phải AI DL.|
| `simulated` | Đọc ground truth của video mô phỏng (có nhiễu). Chỉ dùng để   |
|             | demo luồng hệ thống — KHÔNG phải kết quả AI.                  |

`auto`: thử yolo → onnx → hog theo thứ tự.

Ghi chú trung thực: hệ thống KHÔNG tuyên bố mAP50 = 85%. Chỉ số thật phải đo
bằng `scripts/evaluate.py` trên tập dữ liệu có nhãn.
"""
from __future__ import annotations

import functools
import importlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from app.config import resolve_path

PERSON_CLASS_ID = 0  # class "person" trong COCO (YOLOv8 pretrained)
log = logging.getLogger(__name__)


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = PERSON_CLASS_ID
    class_name: str = "person"
    track_id: int | None = None  # chỉ có khi dùng tracker tích hợp của Ultralytics

    @property
    def xyxy(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2], dtype=np.float32)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    @property
    def bottom_center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, self.y2

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def to_dict(self) -> dict:
        return {"bbox": [round(self.x1, 1), round(self.y1, 1), round(self.x2, 1), round(self.y2, 1)],
                "confidence": round(float(self.confidence), 4), "class_id": self.class_id,
                "class_name": self.class_name}


@dataclass
class DetectorInfo:
    backend: str
    model_name: str
    device: str
    is_ai_model: bool
    warning: str | None = None
    extra: dict = field(default_factory=dict)


class DetectorUnavailable(RuntimeError):
    """Backend không dùng được (thiếu thư viện / thiếu file model)."""


# ============================================================ tiện ích chung
def resolve_device(requested: str = "auto") -> str:
    """Chọn thiết bị: CUDA nếu có, nếu không thì CPU (CPU fallback)."""
    if requested and requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except (ImportError, OSError):  # OSError: Windows chặn DLL của PyTorch (WinError 4551...) → dùng CPU
        pass
    return "cpu"


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Non-Maximum Suppression (thuần NumPy) — loại bỏ các box trùng lặp."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_threshold]
    return keep


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize giữ tỉ lệ + đệm viền xám thành ảnh vuông size×size (chuẩn YOLOv8)."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    out[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return out, r, (pad_x, pad_y)


def decode_yolov8_output(output: np.ndarray, conf_threshold: float, iou_threshold: float,
                         ratio: float, pad: tuple[int, int], orig_shape: tuple[int, int],
                         classes: list[int] | None = (PERSON_CLASS_ID,)) -> list[Detection]:
    """
    Giải mã output thô của YOLOv8 (ONNX): shape (1, 4+nc, N) với 4 giá trị đầu
    là (cx, cy, w, h) theo pixel của ảnh letterbox, tiếp theo là điểm của từng class.
    """
    pred = np.squeeze(output, axis=0)
    if pred.shape[0] < pred.shape[1]:  # (84, 8400) → (8400, 84)
        pred = pred.T
    boxes_cxcywh = pred[:, :4]
    class_scores = pred[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores[np.arange(len(class_scores)), class_ids]
    mask = scores >= conf_threshold
    if classes is not None:
        mask &= np.isin(class_ids, list(classes))
    if not mask.any():
        return []
    b, s, c = boxes_cxcywh[mask], scores[mask], class_ids[mask]
    xyxy = np.empty_like(b)
    xyxy[:, 0] = b[:, 0] - b[:, 2] / 2
    xyxy[:, 1] = b[:, 1] - b[:, 3] / 2
    xyxy[:, 2] = b[:, 0] + b[:, 2] / 2
    xyxy[:, 3] = b[:, 1] + b[:, 3] / 2
    # Đưa về tọa độ ảnh gốc
    xyxy[:, [0, 2]] -= pad[0]
    xyxy[:, [1, 3]] -= pad[1]
    xyxy /= ratio
    h, w = orig_shape
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
    keep = nms(xyxy, s, iou_threshold)
    return [Detection(*map(float, xyxy[i]), confidence=float(s[i]), class_id=int(c[i]),
                      class_name="person" if int(c[i]) == PERSON_CLASS_ID else str(int(c[i])))
            for i in keep]


# ================================================================ backends
class BaseDetector:
    backend = "base"

    def __init__(self, conf_threshold: float = 0.35, iou_threshold: float = 0.5,
                 person_only: bool = True):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.person_only = person_only
        self.last_inference_ms: float = 0.0

    def set_thresholds(self, conf: float | None = None, iou: float | None = None) -> None:
        if conf is not None:
            self.conf_threshold = float(min(max(conf, 0.01), 0.99))
        if iou is not None:
            self.iou_threshold = float(min(max(iou, 0.05), 0.95))

    def detect(self, frame: np.ndarray, frame_index: int | None = None) -> list[Detection]:
        t0 = time.perf_counter()
        dets = self._detect(frame, frame_index)
        self.last_inference_ms = (time.perf_counter() - t0) * 1000
        return dets

    def _detect(self, frame: np.ndarray, frame_index: int | None) -> list[Detection]:  # pragma: no cover
        raise NotImplementedError

    def info(self) -> DetectorInfo:  # pragma: no cover
        raise NotImplementedError

    def warmup(self, shape=(480, 640, 3)) -> None:
        try:
            self.detect(np.zeros(shape, dtype=np.uint8), 0)
        except Exception as exc:
            log.warning("Detector %s warmup failed; first inference may fail: %s", self.backend, exc)


class YoloDetector(BaseDetector):
    """YOLOv8 qua Ultralytics. Hỗ trợ yolov8n/s/m... hoặc model tùy chỉnh (.pt)."""

    backend = "yolo"

    def __init__(self, model_path: str = "models/yolov8n.pt", device: str = "auto",
                 imgsz: int = 640, half: bool = False, use_builtin_tracker: bool = False,
                 tracker_cfg: str = "bytetrack.yaml", **kw):
        super().__init__(**kw)
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise DetectorUnavailable("Chưa cài ultralytics (pip install ultralytics)") from e
        except OSError as e:  # vd WinError 4551: chính sách bảo mật chặn DLL của PyTorch
            raise DetectorUnavailable(
                f"Không nạp được PyTorch/Ultralytics ({e}). Hãy dùng backend 'onnx' với file .onnx "
                "(không cần torch) — xem README mục 'Windows chặn PyTorch'.") from e

        path = resolve_path(model_path)
        # Nếu chỉ ghi tên chuẩn (vd "yolov8n.pt") mà chưa có file, Ultralytics sẽ tự tải về.
        source = str(path) if path.exists() else Path(model_path).name
        if not path.exists() and not Path(model_path).name.startswith("yolov8"):
            raise DetectorUnavailable(f"Không tìm thấy model: {path}")
        self.device = resolve_device(device)
        self.half = bool(half and self.device.startswith("cuda"))  # FP16 chỉ có lợi trên GPU
        self.imgsz = imgsz
        self.model_name = Path(source).name
        self.use_builtin_tracker = use_builtin_tracker
        self.tracker_cfg = tracker_cfg
        try:
            self.model = YOLO(source)
        except Exception as e:  # file hỏng / không tải được
            raise DetectorUnavailable(f"Không nạp được model YOLO '{source}': {e}") from e
        names = getattr(self.model, "names", {}) or {}
        self.class_names = names if isinstance(names, dict) else dict(enumerate(names))
        # Model tùy chỉnh có thể có class khác; tìm id của "person" nếu có.
        self.person_ids = [i for i, n in self.class_names.items() if str(n).lower() in ("person", "human", "people", "pedestrian")]
        if not self.person_ids:
            self.person_ids = [PERSON_CLASS_ID]

    def _detect(self, frame, frame_index):
        args = dict(conf=self.conf_threshold, iou=self.iou_threshold, imgsz=self.imgsz,
                    device=self.device, half=self.half, verbose=False,
                    classes=self.person_ids if self.person_only else None)
        if self.use_builtin_tracker:
            results = self.model.track(frame, persist=True, tracker=self.tracker_cfg, **args)
        else:
            results = self.model.predict(frame, **args)
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if getattr(boxes, "id", None) is not None else None
        out = []
        for k in range(len(xyxy)):
            cid = int(clss[k])
            out.append(Detection(*map(float, xyxy[k]), confidence=float(confs[k]), class_id=cid,
                                 class_name=str(self.class_names.get(cid, cid)),
                                 track_id=int(ids[k]) if ids is not None else None))
        return out

    def info(self):
        return DetectorInfo("yolo", self.model_name, self.device, True,
                            extra={"imgsz": self.imgsz, "half": self.half, "person_class_ids": self.person_ids})


class OnnxYoloDetector(BaseDetector):
    """YOLOv8 dạng ONNX (tạo bằng scripts/export_model.py) chạy bằng ONNX Runtime."""

    backend = "onnx"

    def __init__(self, model_path: str = "models/yolov8n.onnx", device: str = "auto", imgsz: int = 640, **kw):
        super().__init__(**kw)
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise DetectorUnavailable("Chưa cài onnxruntime") from e
        path = resolve_path(model_path)
        if path.suffix.lower() != ".onnx":
            path = path.with_suffix(".onnx")
        if not path.exists():
            raise DetectorUnavailable(f"Không tìm thấy model ONNX: {path}")
        providers = ["CPUExecutionProvider"]
        avail = ort.get_available_providers()
        if device != "cpu" and "CUDAExecutionProvider" in avail:
            providers.insert(0, "CUDAExecutionProvider")
        self.session = ort.InferenceSession(str(path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.imgsz = shape[2] if isinstance(shape[2], int) else imgsz
        self.input_fp16 = "float16" in self.session.get_inputs()[0].type
        self.model_name = path.name
        self.device = "cuda" if providers[0].startswith("CUDA") else "cpu"

    def _detect(self, frame, frame_index):
        img, ratio, pad = letterbox(frame, self.imgsz)
        blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        if self.input_fp16:
            blob = blob.astype(np.float16)
        out = self.session.run(None, {self.input_name: blob})[0].astype(np.float32)
        return decode_yolov8_output(out, self.conf_threshold, self.iou_threshold, ratio, pad,
                                    frame.shape[:2], (PERSON_CLASS_ID,) if self.person_only else None)

    def info(self):
        return DetectorInfo("onnx", self.model_name, self.device, True, extra={"imgsz": self.imgsz})


class HogDetector(BaseDetector):
    """
    Dự phòng: HOG + Linear SVM của OpenCV (Dalal & Triggs 2005).
    Chỉ dùng khi chưa có PyTorch/Ultralytics. Phát hiện kém với ảnh nhìn từ trên
    cao hoặc người nằm/ngồi — KHÔNG thay thế được YOLOv8.
    """

    backend = "hog"

    def __init__(self, **kw):
        super().__init__(**kw)
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def _detect(self, frame, frame_index):
        h, w = frame.shape[:2]
        scale = 1.0
        if max(h, w) > 800:  # HOG chậm với ảnh lớn
            scale = 800 / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        rects, weights = self.hog.detectMultiScale(frame, winStride=(8, 8), padding=(8, 8), scale=1.05)
        if len(rects) == 0:
            return []
        weights = np.asarray(weights).reshape(-1)
        # Quy đổi điểm SVM sang [0,1] bằng sigmoid để so sánh được với ngưỡng confidence
        confs = 1 / (1 + np.exp(-weights))
        boxes = np.array([[x, y, x + bw, y + bh] for (x, y, bw, bh) in rects], dtype=np.float32) / scale
        mask = confs >= self.conf_threshold
        boxes, confs = boxes[mask], confs[mask]
        keep = nms(boxes, confs, self.iou_threshold)
        return [Detection(*map(float, boxes[i]), confidence=float(confs[i])) for i in keep]

    def info(self):
        return DetectorInfo("hog", "OpenCV HOG+SVM (people)", "cpu", False,
                            warning="Đang dùng HOG dự phòng (không phải YOLOv8). Cài ultralytics để dùng AI.")


class SimulatedDetector(BaseDetector):
    """
    Đọc nhãn ground truth của video mô phỏng (file *.gt.json) và thêm nhiễu
    (lệch box, bỏ sót, confidence ngẫu nhiên). Dùng để kiểm thử luồng hệ thống
    (tracking → định vị → DB → giao diện) khi chưa có model AI.
    KẾT QUẢ NÀY KHÔNG PHẢI DO AI TẠO RA.
    """

    backend = "simulated"

    def __init__(self, gt_path: str | Path, miss_rate: float = 0.08, jitter_px: float = 2.0,
                 seed: int = 42, **kw):
        super().__init__(**kw)
        path = resolve_path(gt_path)
        if not path.exists():
            raise DetectorUnavailable(f"Không có file ground truth: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        self.frames: dict[int, list] = {int(k): v for k, v in data.get("frames", {}).items()}
        self.miss_rate = miss_rate
        self.jitter_px = jitter_px
        self.rng = np.random.default_rng(seed)
        self.gt_path = path

    def _detect(self, frame, frame_index):
        if frame_index is None:
            return []
        out = []
        for obj in self.frames.get(int(frame_index), []):
            if self.rng.random() < self.miss_rate:
                continue
            x1, y1, x2, y2 = obj["bbox"]
            j = self.rng.normal(0, self.jitter_px, 4)
            conf = float(np.clip(self.rng.normal(0.78, 0.1), 0.2, 0.99))
            if conf < self.conf_threshold:
                continue
            out.append(Detection(x1 + j[0], y1 + j[1], x2 + j[2], y2 + j[3], confidence=conf))
        return out

    def info(self):
        return DetectorInfo("simulated", f"Ground-truth simulator ({self.gt_path.name})", "cpu", False,
                            warning="CHẾ ĐỘ MÔ PHỎNG: phát hiện lấy từ ground truth + nhiễu, KHÔNG phải AI.")


# ================================================================= factory
def gt_path_for_video(video_path: str | Path) -> Path:
    p = resolve_path(str(video_path))
    return p.with_suffix(".gt.json")


def create_detector(backend: str = "auto", model_path: str = "models/yolov8n.pt",
                    conf: float = 0.35, iou: float = 0.5, imgsz: int = 640,
                    device: str = "auto", half: bool = False, video_path: str | None = None,
                    ) -> tuple[BaseDetector, list[str]]:
    """
    Tạo detector theo backend yêu cầu. Trả về (detector, danh sách cảnh báo).
    Với `auto`: yolo → onnx → hog. Không bao giờ tự chọn `simulated`
    (phải chọn tường minh để tránh nhầm lẫn với kết quả AI thật).
    """
    warnings: list[str] = []
    common = dict(conf_threshold=conf, iou_threshold=iou)
    order = ["yolo", "onnx", "hog"] if backend == "auto" else [backend]
    for b in order:
        try:
            if b == "yolo":
                return YoloDetector(model_path, device=device, imgsz=imgsz, half=half, **common), warnings
            if b == "onnx":
                onnx_path = model_path if model_path.endswith(".onnx") else str(Path(model_path).with_suffix(".onnx"))
                return OnnxYoloDetector(onnx_path, device=device, imgsz=imgsz, **common), warnings
            if b == "hog":
                det = HogDetector(**common)
                warnings.append(det.info().warning)
                return det, warnings
            if b == "simulated":
                if not video_path:
                    raise DetectorUnavailable("Chế độ simulated cần video có file .gt.json")
                det = SimulatedDetector(gt_path_for_video(video_path), **common)
                warnings.append(det.info().warning)
                return det, warnings
            raise DetectorUnavailable(f"Backend không hợp lệ: {b}")
        except DetectorUnavailable as e:
            warnings.append(f"[{b}] {e}")
    raise DetectorUnavailable("; ".join(warnings))


@functools.lru_cache(maxsize=None)
def _can_import(mod: str) -> bool:
    """Thử import THẬT (không chỉ find_spec) vì thư viện có thể cài rồi nhưng bị chặn khi nạp DLL."""
    try:
        importlib.import_module(mod)
        return True
    except Exception:  # ImportError, OSError (WinError 4551)... đều coi là không dùng được
        return False


def available_backends() -> dict[str, bool]:
    return {"yolo": _can_import("ultralytics"), "onnx": _can_import("onnxruntime"), "hog": True,
            "simulated": True, "torch": _can_import("torch")}
