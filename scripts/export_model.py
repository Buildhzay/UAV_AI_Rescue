"""
Module 10 — Tối ưu mô hình: xuất YOLOv8 .pt sang ONNX (FP32 / FP16 / INT8) và TensorRT, rồi ĐO lại.

  python scripts/export_model.py --model models/yolov8n.pt
  python scripts/export_model.py --model models/yolov8n.pt --formats onnx onnx_fp16 onnx_int8 --imgsz 640
  python scripts/export_model.py --model models/best.pt --formats onnx onnx_int8 --dataset datasets/my_uav_people
  python scripts/export_model.py --model models/yolov8n.pt --formats engine      # cần GPU NVIDIA + TensorRT

Với mỗi biến thể, script báo cáo: kích thước file, FPS/độ trễ (đo trên video), và — nếu có --dataset —
mAP50 / mAP50-95. KHÔNG có giả định nào về việc lượng tử hóa "luôn nhanh hơn": INT8 động trên CPU
có thể chậm hơn hoặc kém chính xác hơn FP32; kết quả đo mới là căn cứ.

Ghi chú kỹ thuật:
  * onnx       : FP32, chạy bằng ONNX Runtime (CPU/GPU).
  * onnx_fp16  : chuyển trọng số sang FP16 (cần `onnxconverter-common`); thường chỉ lợi trên GPU.
  * onnx_int8  : lượng tử hóa động (onnxruntime.quantization.quantize_dynamic, trọng số QUInt8).
                 Lượng tử hóa tĩnh (có hiệu chỉnh trên ảnh thật) cho kết quả tốt hơn nhưng cần dữ liệu hiệu chỉnh.
  * engine     : TensorRT qua Ultralytics (FP16), chỉ khi có CUDA + tensorrt.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.config import get_settings, resolve_path  # noqa: E402
from app.core.detector import DetectorUnavailable, OnnxYoloDetector, YoloDetector  # noqa: E402
from app.database.database import Database  # noqa: E402
from app.database.repository import Repository  # noqa: E402
from benchmark import benchmark_detector  # noqa: E402

FORMATS = ("onnx", "onnx_fp16", "onnx_int8", "engine")


def export_onnx(pt_path: Path, imgsz: int) -> Path:
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise SystemExit("Cần cài ultralytics để export: pip install ultralytics") from e
    out = YOLO(str(pt_path)).export(format="onnx", imgsz=imgsz, simplify=False, dynamic=False)
    return Path(out)


def to_fp16(src: Path, dst: Path) -> Path:
    try:
        import onnx
        from onnxconverter_common import float16
    except ImportError as e:
        raise RuntimeError("Thiếu thư viện: pip install onnx onnxconverter-common") from e
    model = float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=False)
    onnx.save(model, str(dst))
    return dst


def to_int8_dynamic(src: Path, dst: Path) -> Path:
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as e:
        raise RuntimeError("Thiếu onnxruntime: pip install onnxruntime") from e
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QUInt8)
    return dst


def export_engine(pt_path: Path, imgsz: int) -> Path:
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as e:
        raise RuntimeError("Cần torch + ultralytics") from e
    if not torch.cuda.is_available():
        raise RuntimeError("TensorRT cần GPU NVIDIA + CUDA — máy này không có, bỏ qua")
    return Path(YOLO(str(pt_path)).export(format="engine", imgsz=imgsz, half=True))


def main() -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=s.model_path)
    ap.add_argument("--formats", nargs="+", default=["onnx", "onnx_int8"], choices=FORMATS)
    ap.add_argument("--imgsz", type=int, default=s.imgsz)
    ap.add_argument("--video", default=s.video_source, help="Video dùng để đo FPS/latency")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--dataset", default=None, help="Dataset YOLO để đo mAP (tùy chọn)")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    pt = resolve_path(args.model)
    if not pt.exists():
        print(f"Không thấy {pt}. Chạy: python scripts/download_model.py", file=sys.stderr)
        return 1
    rows: list[dict] = []

    def measure(name: str, path: Path, det) -> None:
        det.model_path = str(path)
        row = {"variant": name, "file": path.name, "size_mb": round(path.stat().st_size / 1e6, 2)}
        try:
            r = benchmark_detector(det, args.video, args.frames, 10)
            row.update(fps=r["fps"], latency_mean_ms=r["latency_mean_ms"], latency_p95_ms=r["latency_p95_ms"],
                       inference_ms=r["inference_ms"], device=r["device"])
        except Exception as e:  # noqa: BLE001
            row["error"] = f"đo tốc độ lỗi: {e}"
        if args.dataset:
            try:
                from evaluate import evaluate_on_yolo_dataset
                ev = evaluate_on_yolo_dataset(det, args.dataset, "val", conf=0.001)
                row.update(map50=round(ev.map50, 4), map50_95=round(ev.map50_95, 4))
            except Exception as e:  # noqa: BLE001
                row["eval_error"] = str(e)
        rows.append(row)
        print("  →", {k: v for k, v in row.items() if k != "file"})

    print(f"Đo bản gốc {pt.name} ...")
    try:
        measure("pytorch_fp32", pt, YoloDetector(str(pt), device="cpu", imgsz=args.imgsz, half=False))
    except DetectorUnavailable as e:
        print("Không đo được bản PyTorch:", e)

    onnx_path: Path | None = None
    for fmt in args.formats:
        print(f"Xuất {fmt} ...")
        try:
            if fmt == "engine":
                p = export_engine(pt, args.imgsz)
                measure("tensorrt_fp16", p, YoloDetector(str(p), device="cuda:0", imgsz=args.imgsz))
                continue
            if onnx_path is None:
                onnx_path = export_onnx(pt, args.imgsz)
            if fmt == "onnx":
                p = onnx_path
            elif fmt == "onnx_fp16":
                p = to_fp16(onnx_path, onnx_path.with_name(onnx_path.stem + "_fp16.onnx"))
            else:
                p = to_int8_dynamic(onnx_path, onnx_path.with_name(onnx_path.stem + "_int8.onnx"))
            measure(fmt, p, OnnxYoloDetector(str(p), device="cpu", imgsz=args.imgsz))
        except (RuntimeError, DetectorUnavailable, SystemExit) as e:
            print(f"  ✗ {fmt}: {e}", file=sys.stderr)
            rows.append({"variant": fmt, "error": str(e)})

    print("\n{:16} {:>9} {:>8} {:>9} {:>8} {:>10}".format("variant", "size MB", "FPS", "mean ms", "mAP50", "mAP50-95"))
    for r in rows:
        print("{:16} {:>9} {:>8} {:>9} {:>8} {:>10}".format(
            r["variant"], r.get("size_mb", "-"), r.get("fps", "-"), r.get("latency_mean_ms", "-"),
            r.get("map50", "n/a"), r.get("map50_95", "n/a")))
    if not args.dataset:
        print("\n(mAP: n/a — chưa truyền --dataset, nên KHÔNG có số liệu độ chính xác trước/sau tối ưu.)")

    if rows and not args.no_save:
        out_dir = s.data_dir / "benchmarks"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"export_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        db = Database(s.db_path)
        repo = Repository(db)
        for r in rows:
            if "error" in r and "fps" not in r:
                continue
            repo.add_performance("export", backend=r["variant"], model_name=r["file"], device=r.get("device"),
                                 imgsz=args.imgsz, frames=args.frames, fps=r.get("fps"),
                                 latency_mean_ms=r.get("latency_mean_ms"), latency_p95_ms=r.get("latency_p95_ms"),
                                 inference_ms=r.get("inference_ms"), model_size_mb=r.get("size_mb"),
                                 map50=r.get("map50"), map50_95=r.get("map50_95"), dataset=args.dataset)
        db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
