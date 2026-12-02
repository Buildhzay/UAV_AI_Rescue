"""
Đánh giá độ chính xác phát hiện người: Precision, Recall, mAP50, mAP50-95.

1) Trên dataset YOLO có nhãn (khuyến nghị — đây là cách duy nhất để có số liệu đáng tin):
     python scripts/evaluate.py --dataset datasets/my_uav_people --split val --backend yolo --model models/yolov8n.pt

2) Trên video mô phỏng có ground truth (kiểm tra nhanh pipeline, KHÔNG đại diện cho ảnh UAV thật):
     python scripts/evaluate.py --backend hog --stride 10

mAP được tính bằng app/core/evaluation.py (nội suy 101 điểm kiểu COCO) cho class `person`, nên so sánh
được giữa mọi backend. Dùng --conf thấp (0.001) để mAP không bị cắt bởi ngưỡng. Kết quả lưu vào bảng
performance_stats (kind='evaluation'), hiển thị ở trang "AI Model Performance".

Mục tiêu thiết kế mAP50 = 85% CHỈ là mục tiêu. Hệ thống không tuyên bố đạt mức này.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import get_settings, resolve_path  # noqa: E402
from app.core.detector import DetectorUnavailable, create_detector, gt_path_for_video  # noqa: E402
from app.core.evaluation import EvalResult, evaluate_detections  # noqa: E402
from app.database.database import Database  # noqa: E402
from app.database.repository import Repository  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def read_yolo_labels(label_path: Path, w: int, h: int, person_class: int) -> list[tuple]:
    """Đọc file nhãn YOLO (class cx cy w h chuẩn hóa) → danh sách (x1,y1,x2,y2) pixel của class person."""
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5 or int(float(parts[0])) != person_class:
            continue
        cx, cy, bw, bh = (float(x) for x in parts[1:5])
        boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def evaluate_on_yolo_dataset(detector, dataset: str | Path, split: str = "val", conf: float = 0.001,
                             person_class: int = 0, limit: int | None = None) -> EvalResult:
    root = resolve_path(str(dataset))
    img_dir, lbl_dir = root / "images" / split, root / "labels" / split
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Không thấy thư mục ảnh: {img_dir} (cấu trúc: images/{split}, labels/{split})")
    files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    if limit:
        files = files[:limit]
    if not files:
        raise FileNotFoundError(f"Thư mục {img_dir} không có ảnh")
    detector.set_thresholds(conf=conf)
    preds, gts = {}, {}
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts[f.name] = read_yolo_labels(lbl_dir / (f.stem + ".txt"), w, h, person_class)
        preds[f.name] = [(d.x1, d.y1, d.x2, d.y2, d.confidence) for d in detector.detect(img, i)]
    return evaluate_detections(preds, gts, conf_for_pr=0.25)


def evaluate_on_video_gt(detector, video: str, stride: int = 10, conf: float = 0.25) -> EvalResult:
    gt_file = gt_path_for_video(video)
    if not gt_file.exists():
        raise FileNotFoundError(f"Không có ground truth: {gt_file} (chạy scripts/make_demo_video.py)")
    gt = json.loads(gt_file.read_text(encoding="utf-8"))["frames"]
    cap = cv2.VideoCapture(str(resolve_path(video)))
    detector.set_thresholds(conf=conf)
    preds, gts, idx = {}, {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            gts[idx] = [tuple(o["bbox"]) for o in gt.get(str(idx), [])]
            preds[idx] = [(d.x1, d.y1, d.x2, d.y2, d.confidence) for d in detector.detect(frame, idx)]
        idx += 1
    cap.release()
    return evaluate_detections(preds, gts, conf_for_pr=conf)


def main() -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=None, help="Thư mục dataset YOLO (images/, labels/)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--video", default=s.video_source, help="Video mô phỏng có .gt.json (khi không có --dataset)")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--backend", default="auto", choices=["auto", "yolo", "onnx", "hog", "simulated"])
    ap.add_argument("--model", default=s.model_path)
    ap.add_argument("--imgsz", type=int, default=s.imgsz)
    ap.add_argument("--device", default=s.device)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--person-class", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="Chỉ đánh giá N ảnh đầu (chạy thử)")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    try:
        det, warns = create_detector(args.backend, args.model, args.conf, s.iou_threshold, args.imgsz, args.device,
                                     False, video_path=args.video)
    except DetectorUnavailable as e:
        print(f"Không tạo được detector: {e}", file=sys.stderr)
        return 1
    for w in warns:
        print("CẢNH BÁO:", w)
    info = det.info()
    try:
        if args.dataset:
            res = evaluate_on_yolo_dataset(det, args.dataset, args.split, args.conf, args.person_class, args.limit)
            ds = Path(args.dataset).name + f"/{args.split}"
        else:
            res = evaluate_on_video_gt(det, args.video, args.stride, max(args.conf, 0.25))
            ds = f"synthetic:{Path(args.video).name}"
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1

    print(f"\nBackend: {info.backend} | model: {info.model_name} | dữ liệu: {ds}")
    print(f"Ảnh: {res.num_images}  GT: {res.num_gt}  Dự đoán: {res.num_pred}")
    print(f"mAP50 = {res.map50:.4f}   mAP50-95 = {res.map50_95:.4f}   Precision@0.25 = {res.precision:.3f}   "
          f"Recall@0.25 = {res.recall:.3f}")
    if not info.is_ai_model:
        print("LƯU Ý: backend này KHÔNG phải mô hình học sâu — số liệu chỉ để kiểm tra pipeline.")
    if args.dataset is None:
        print("LƯU Ý: đây là ảnh đồ họa mô phỏng; không đại diện cho độ chính xác trên ảnh UAV thật.")

    if not args.no_save:
        db = Database(s.db_path)
        Repository(db).add_performance(
            "evaluation", backend=info.backend, model_name=info.model_name, device=info.device, imgsz=args.imgsz,
            frames=res.num_images, map50=res.map50, map50_95=res.map50_95, precision=res.precision,
            recall=res.recall, dataset=ds,
            notes=("" if info.is_ai_model else "KHÔNG phải AI. ") + ("Dữ liệu mô phỏng. " if not args.dataset else ""),
            extra_json={"ap_per_iou": res.ap_per_iou, "num_gt": res.num_gt, "time": time.time()})
        db.close()
        print("Đã lưu vào performance_stats.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
