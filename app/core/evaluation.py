"""
Đánh giá độ chính xác phát hiện: Precision, Recall, AP, mAP50, mAP50-95.

Cài đặt theo cách tính của COCO (nội suy 101 điểm), dùng cho 1 class (person).
Dùng được với bất kỳ backend nào (YOLO, ONNX, HOG...) miễn là có nhãn ground truth.
Với dataset chuẩn YOLO, `scripts/evaluate.py` còn có thể gọi `model.val()` của
Ultralytics để đối chiếu.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from app.core.tracker import iou_matrix


@dataclass
class EvalResult:
    map50: float
    map50_95: float
    precision: float      # tại IoU 0.5, mọi detection đã lọc theo ngưỡng conf
    recall: float
    num_images: int
    num_gt: int
    num_pred: int
    ap_per_iou: dict

    def to_dict(self) -> dict:
        return asdict(self)


def average_precision(tp: np.ndarray, conf: np.ndarray, num_gt: int) -> float:
    """AP từ danh sách TP/FP (đã gắn cờ) và confidence — nội suy 101 điểm kiểu COCO."""
    if num_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    order = np.argsort(-conf, kind="stable")
    tp = tp[order].astype(np.float64)
    fp = 1 - tp
    tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
    recall = tp_c / num_gt
    precision = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    # Đường bao precision không tăng (precision envelope)
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x)) if hasattr(np, "trapezoid") else float(np.trapz(np.interp(x, mrec, mpre), x))


def match_image(pred_boxes: np.ndarray, pred_conf: np.ndarray, gt_boxes: np.ndarray, iou_thr: float) -> np.ndarray:
    """Ghép tham lam theo confidence giảm dần (chuẩn COCO). Trả về cờ TP cho từng prediction."""
    tp = np.zeros(len(pred_boxes), dtype=bool)
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return tp
    ious = iou_matrix(pred_boxes, gt_boxes)
    used = np.zeros(len(gt_boxes), dtype=bool)
    for i in np.argsort(-pred_conf, kind="stable"):
        cand = np.where(~used & (ious[i] >= iou_thr))[0]
        if len(cand):
            j = cand[np.argmax(ious[i, cand])]
            used[j] = True
            tp[i] = True
    return tp


def evaluate_detections(preds: dict, gts: dict, conf_for_pr: float = 0.25) -> EvalResult:
    """
    preds: {image_id: [(x1,y1,x2,y2,conf), ...]}
    gts:   {image_id: [(x1,y1,x2,y2), ...]}
    Ảnh có trong gts mà không có trong preds được tính là không phát hiện gì.
    """
    image_ids = sorted(set(gts) | set(preds), key=str)
    num_gt = sum(len(gts.get(i, [])) for i in image_ids)
    num_pred = sum(len(preds.get(i, [])) for i in image_ids)
    thresholds = np.round(np.arange(0.5, 0.96, 0.05), 2)
    ap = {}
    p50 = r50 = 0.0
    for thr in thresholds:
        all_tp, all_conf = [], []
        for img in image_ids:
            p = np.asarray(preds.get(img, []), dtype=np.float32).reshape(-1, 5)
            g = np.asarray(gts.get(img, []), dtype=np.float32).reshape(-1, 4)
            all_tp.append(match_image(p[:, :4], p[:, 4], g, thr))
            all_conf.append(p[:, 4])
        tp = np.concatenate(all_tp) if all_tp else np.zeros(0, bool)
        conf = np.concatenate(all_conf) if all_conf else np.zeros(0)
        ap[float(thr)] = average_precision(tp, conf, num_gt)
        if abs(thr - 0.5) < 1e-6:
            sel = conf >= conf_for_pr
            p50 = float(tp[sel].sum() / max(sel.sum(), 1))
            r50 = float(tp[sel].sum() / max(num_gt, 1))
    vals = [v for v in ap.values() if not np.isnan(v)]
    return EvalResult(map50=float(ap[0.5]) if not np.isnan(ap[0.5]) else 0.0,
                      map50_95=float(np.mean(vals)) if vals else 0.0,
                      precision=p50, recall=r50, num_images=len(image_ids), num_gt=num_gt,
                      num_pred=num_pred, ap_per_iou={str(k): round(v, 4) for k, v in ap.items()})
