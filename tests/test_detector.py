"""Module 3 — detector: NMS, giải mã YOLOv8 ONNX, ngưỡng, factory/fallback, detector mô phỏng."""
import numpy as np
import pytest

from app.core.detector import (BaseDetector, Detection, DetectorUnavailable, SimulatedDetector, available_backends,
                               create_detector, decode_yolov8_output, letterbox, nms)


def test_nms_removes_overlapping_boxes_keeps_best():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105], [300, 300, 400, 400]], dtype=np.float32)
    scores = np.array([0.6, 0.9, 0.7])
    keep = nms(boxes, scores, 0.5)
    assert sorted(keep) == [1, 2]          # box 0 trùng box 1 (điểm cao hơn) → bị loại


def test_nms_empty():
    assert nms(np.zeros((0, 4)), np.zeros(0), 0.5) == []


def test_letterbox_keeps_aspect_and_pads():
    img = np.zeros((100, 200, 3), np.uint8)
    out, ratio, (px, py) = letterbox(img, 640)
    assert out.shape == (640, 640, 3)
    assert ratio == pytest.approx(3.2)
    assert px == 0 and py == (640 - 320) // 2


def test_decode_yolov8_output_maps_back_to_original_coordinates():
    # 1 ảnh gốc 200x100 → letterbox 640 (ratio 3.2, pad_y 160). Đặt 1 người tại (100,50) kích thước 40x80 (ảnh gốc)
    ratio, pad = 3.2, (0, 160)
    cx, cy, w, h = 100 * ratio + pad[0], 50 * ratio + pad[1], 40 * ratio, 80 * ratio
    out = np.zeros((1, 84, 8400), dtype=np.float32)         # dạng thật của YOLOv8: (1, 4+80, 8400 anchor)
    out[0, :4, 0] = [cx, cy, w, h]; out[0, 4, 0] = 0.9       # person 0.9
    out[0, :4, 1] = [cx, cy, w, h]; out[0, 5, 1] = 0.95      # class khác (bicycle) → phải bị lọc
    out[0, :4, 2] = [10, 10, 5, 5]; out[0, 4, 2] = 0.1       # person nhưng dưới ngưỡng
    dets = decode_yolov8_output(out, 0.3, 0.5, ratio, pad, (100, 200))
    assert len(dets) == 1
    d = dets[0]
    assert d.confidence == pytest.approx(0.9, abs=1e-5)
    assert (d.x1, d.y1, d.x2, d.y2) == pytest.approx((80, 10, 120, 90), abs=0.5)


def test_decode_handles_transposed_layout():
    out = np.zeros((1, 2100, 84), dtype=np.float32)   # (1, N, 84) với N > 84 → vẫn phải đọc được
    out[0, 0, :4] = [320, 320, 64, 128]; out[0, 0, 4] = 0.8
    assert len(decode_yolov8_output(out, 0.3, 0.5, 1.0, (0, 0), (640, 640))) == 1


def test_thresholds_are_clamped():
    d = BaseDetector()
    d.set_thresholds(conf=5, iou=-1)
    assert 0 < d.conf_threshold < 1 and 0 < d.iou_threshold < 1
    d.set_thresholds(conf=0.42)
    assert d.conf_threshold == pytest.approx(0.42) and d.iou_threshold < 0.1   # iou giữ nguyên giá trị đã kẹp


def test_detection_geometry():
    d = Detection(10, 20, 50, 100, 0.9)
    assert d.center == (30, 60) and d.bottom_center == (30, 100) and d.area == 40 * 80


def test_simulated_detector_is_flagged_not_ai(demo_video):
    det = SimulatedDetector(demo_video.with_suffix(".gt.json"), miss_rate=0, jitter_px=0)
    info = det.info()
    assert info.is_ai_model is False and info.warning and "KHÔNG" in info.warning


def test_simulated_detector_returns_ground_truth(demo_video, blank_frame):
    import json

    gt = json.loads(demo_video.with_suffix(".gt.json").read_text(encoding="utf-8"))["frames"]
    idx = next(int(k) for k, v in gt.items() if len(v) >= 2)
    det = SimulatedDetector(demo_video.with_suffix(".gt.json"), miss_rate=0, jitter_px=0)
    det.set_thresholds(conf=0.01)
    assert len(det.detect(blank_frame, idx)) == len(gt[str(idx)])
    assert det.last_inference_ms >= 0


def test_simulated_requires_gt_file(tmp_path):
    with pytest.raises(DetectorUnavailable):
        SimulatedDetector(tmp_path / "missing.gt.json")


def test_factory_hog_fallback_warns_it_is_not_yolo():
    det, warns = create_detector("hog")
    assert det.backend == "hog" and not det.info().is_ai_model
    assert any("HOG" in w for w in warns)


def test_factory_never_auto_selects_simulated():
    try:
        det, _ = create_detector("auto", model_path="khong_ton_tai_custom.pt")
    except DetectorUnavailable:
        return
    assert det.backend != "simulated"


def test_factory_unknown_backend_and_missing_models():
    with pytest.raises(DetectorUnavailable):
        create_detector("khong_co")
    with pytest.raises(DetectorUnavailable):
        create_detector("onnx", model_path="models/khong_ton_tai.onnx")
    with pytest.raises(DetectorUnavailable):
        create_detector("yolo", model_path="khong_ton_tai_custom.pt")   # tên không phải yolov8* → không tự tải
    with pytest.raises(DetectorUnavailable):
        create_detector("simulated")          # thiếu video → không đoán


def test_available_backends_shape():
    b = available_backends()
    assert b["hog"] is True and b["simulated"] is True and set(b) >= {"yolo", "onnx", "torch"}


def test_blocked_torch_oserror_falls_back_instead_of_crashing(monkeypatch):
    """Windows có thể chặn DLL của PyTorch (OSError, vd WinError 4551): 'auto' phải rơi về backend khác."""
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name.split(".")[0] in ("ultralytics", "torch"):
            raise OSError("[WinError 4551] Application Control policy has blocked this file")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    from app.core.detector import resolve_device
    assert resolve_device("auto") == "cpu"
    det, warns = create_detector("auto", model_path="models/khong_ton_tai.pt")
    assert det.backend in ("onnx", "hog")
    assert any("[yolo]" in w for w in warns)
