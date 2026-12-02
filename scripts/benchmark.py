"""
Benchmark hiệu năng THỰC TẾ của pipeline (Preprocess → Detect → Track → Localize).

  python scripts/benchmark.py                                  # backend auto, video demo
  python scripts/benchmark.py --backend yolo --model models/yolov8n.pt --imgsz 640 320
  python scripts/benchmark.py --backend yolo onnx hog --video data/videos/x.mp4 --frames 300
  python scripts/benchmark.py --preprocess clahe,denoise      # đo ảnh hưởng của tiền xử lý

Cách đo: đọc video KHÔNG giới hạn tốc độ (không chờ theo FPS gốc), bỏ qua --warmup frame đầu,
đo thời gian từng giai đoạn bằng time.perf_counter. FPS = số frame / tổng thời gian xử lý.
Kết quả lưu vào data/benchmarks/*.json và bảng performance_stats (kind='benchmark').

Lưu ý trung thực: số liệu chỉ đúng cho phần cứng + video + cấu hình đã đo. Backend `simulated`
KHÔNG phải AI (chỉ đo chi phí phần còn lại của pipeline).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import get_settings, resolve_path  # noqa: E402
from app.core.detector import DetectorUnavailable, create_detector  # noqa: E402
from app.core.image_preprocessing import Preprocessor, PreprocessConfig  # noqa: E402
from app.core.pipeline import RescuePipeline  # noqa: E402
from app.core.tracker import ByteTracker  # noqa: E402
from app.core.video_source import VideoSource  # noqa: E402
from app.database.database import Database  # noqa: E402
from app.database.repository import Repository  # noqa: E402
from app.services.telemetry_service import telemetry_for_source  # noqa: E402


def hardware_info() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "cpu": platform.processor() or platform.machine()}
    try:
        import os
        info["cpu_count"] = os.cpu_count()
    except Exception:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        info["torch"] = None
    return info


def benchmark_detector(detector, source: str, frames: int = 200, warmup: int = 10,
                       preprocess: PreprocessConfig | None = None, hfov: float = 70.0) -> dict:
    """Đo pipeline đầy đủ với detector cho trước. Trả về dict kết quả."""
    settings = get_settings()
    vs = VideoSource(source, loop=True, realtime=False)
    vs.open()
    telem = telemetry_for_source(source, settings)
    pipe = RescuePipeline(detector, Preprocessor(preprocess or PreprocessConfig()), ByteTracker(), hfov_deg=hfov,
                          draw=False)
    totals, stages = [], {"preprocess": [], "inference": [], "tracking": [], "localization": []}
    n_det, measured = 0, 0
    wall0 = None
    try:
        while measured < frames:
            pkt = vs.read()
            if pkt is None:
                break
            pose = telem.pose_at(pkt.index, pkt.video_time_s)
            t0 = time.perf_counter()
            res = pipe.process(pkt.frame, pkt.index, pose)
            dt = (time.perf_counter() - t0) * 1000
            if warmup > 0:  # bỏ các frame đầu (nạp cache, khởi tạo kernel...)
                warmup -= 1
                continue
            if wall0 is None:
                wall0 = time.perf_counter() - dt / 1000
            totals.append(dt)
            for k in stages:
                stages[k].append(res.timings_ms[k])
            n_det += len(res.detections)
            measured += 1
        wall = time.perf_counter() - wall0 if wall0 else 0.0
    finally:
        vs.close()
    if not totals:
        raise RuntimeError("Không đọc được frame nào để đo")
    t = np.array(totals)
    info = detector.info()
    return {
        "backend": info.backend, "model_name": info.model_name, "device": info.device,
        "is_ai_model": info.is_ai_model, "imgsz": getattr(detector, "imgsz", None),
        "frames": len(totals), "fps": round(len(totals) / wall, 2) if wall > 0 else 0.0,
        "latency_mean_ms": round(float(t.mean()), 2), "latency_p50_ms": round(float(np.percentile(t, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(t, 95)), 2),
        "preprocess_ms": round(float(np.mean(stages["preprocess"])), 2),
        "inference_ms": round(float(np.mean(stages["inference"])), 2),
        "tracking_ms": round(float(np.mean(stages["tracking"])), 2),
        "localization_ms": round(float(np.mean(stages["localization"])), 3),
        "avg_detections_per_frame": round(n_det / len(totals), 2),
        "frame_size": [vs.width, vs.height], "source": str(source),
        "model_size_mb": _model_size_mb(getattr(detector, "model_path", None)),
    }


def _model_size_mb(path: str | None) -> float | None:
    if not path:
        return None
    p = resolve_path(path)
    return round(p.stat().st_size / 1e6, 2) if p.is_file() else None


def parse_preprocess(spec: str) -> PreprocessConfig:
    cfg = PreprocessConfig()
    for name in [s.strip() for s in spec.split(",") if s.strip()]:
        key = {"clahe": "clahe_enabled", "denoise": "denoise_enabled", "gamma": "gamma_enabled",
               "sharpen": "sharpen_enabled", "contrast": "brightness_contrast_enabled",
               "resize": "resize_enabled"}.get(name)
        if key is None:
            raise SystemExit(f"Bộ lọc không hợp lệ: {name}")
        setattr(cfg, key, True)
    cfg.clamp()
    return cfg


def print_table(rows: list[dict]) -> None:
    head = f"{'backend':9} {'model':28} {'dev':6} {'imgsz':>5} {'FPS':>7} {'mean ms':>8} {'p95 ms':>8} {'infer ms':>9}"
    print("\n" + head + "\n" + "-" * len(head))
    for r in rows:
        flag = "" if r["is_ai_model"] else "  (KHÔNG phải AI)"
        print(f"{r['backend']:9} {str(r['model_name'])[:28]:28} {r['device']:6} {str(r['imgsz'] or '-'):>5} "
              f"{r['fps']:7.1f} {r['latency_mean_ms']:8.1f} {r['latency_p95_ms']:8.1f} {r['inference_ms']:9.1f}{flag}")


def main() -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default=s.video_source)
    ap.add_argument("--backend", nargs="+", default=["auto"], help="auto yolo onnx hog simulated")
    ap.add_argument("--model", default=s.model_path)
    ap.add_argument("--imgsz", nargs="+", type=int, default=[s.imgsz], help="Có thể truyền nhiều giá trị để so sánh")
    ap.add_argument("--device", default=s.device)
    ap.add_argument("--conf", type=float, default=s.conf_threshold)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--preprocess", default="", help="vd: clahe,denoise")
    ap.add_argument("--no-save", action="store_true", help="Không ghi vào DB/JSON")
    args = ap.parse_args()

    pre = parse_preprocess(args.preprocess)
    results, errors = [], []
    for backend in args.backend:
        for imgsz in args.imgsz:
            try:
                det, warns = create_detector(backend, args.model, args.conf, s.iou_threshold, imgsz, args.device,
                                             False, video_path=args.video)
            except DetectorUnavailable as e:
                errors.append(f"[{backend} @ {imgsz}] bỏ qua: {e}")
                continue
            for w in warns:
                print("CẢNH BÁO:", w)
            det.model_path = args.model
            print(f"Đang đo {det.info().backend} imgsz={imgsz} ({args.frames} frame)...")
            try:
                r = benchmark_detector(det, args.video, args.frames, args.warmup, pre)
            except Exception as e:  # noqa: BLE001 - báo lỗi rõ ràng rồi đo tiếp cấu hình khác
                errors.append(f"[{backend} @ {imgsz}] lỗi khi đo: {e}")
                continue
            r["preprocessing"] = pre.to_dict() if args.preprocess else "none"
            results.append(r)
    if results:
        print_table(results)
        ai = [r for r in results if r["is_ai_model"]]
        if ai:
            met = [r for r in ai if r["fps"] >= 30]
            print(f"\nMục tiêu thiết kế > 30 FPS: {'ĐẠT' if met else 'CHƯA ĐẠT'} trên phần cứng này "
                  f"({len(met)}/{len(ai)} cấu hình AI). Đây là số đo thật, không phải ước tính.")
        else:
            print("\nKhông có backend AI nào được đo (chỉ HOG/simulated) → chưa kết luận được về mục tiêu 30 FPS "
                  "của YOLOv8. Cài ultralytics + tải model rồi chạy lại.")
    for e in errors:
        print("LƯU Ý:", e, file=sys.stderr)
    if not results:
        return 1

    if not args.no_save:
        out = {"created_at": time.time(), "hardware": hardware_info(), "results": results}
        out_dir = s.data_dir / "benchmarks"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"benchmark_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        db = Database(s.db_path)
        repo = Repository(db)
        for r in results:
            repo.add_performance("benchmark", backend=r["backend"], model_name=r["model_name"], device=r["device"],
                                 imgsz=r["imgsz"], frames=r["frames"], fps=r["fps"],
                                 latency_mean_ms=r["latency_mean_ms"], latency_p95_ms=r["latency_p95_ms"],
                                 preprocess_ms=r["preprocess_ms"], inference_ms=r["inference_ms"],
                                 tracking_ms=r["tracking_ms"], model_size_mb=r["model_size_mb"],
                                 notes=("" if r["is_ai_model"] else "KHÔNG phải AI. ") + f"video={Path(r['source']).name}",
                                 extra_json={"hardware": out["hardware"], "preprocessing": r["preprocessing"]})
        db.close()
        print(f"\nĐã lưu: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
