"""
Khởi chạy hệ thống UAV AI Rescue.

  python run.py                 # Demo 1 lệnh: trung tâm chỉ huy + UAV mô phỏng tích hợp
  python run.py --autostart     # ... và tự bắt đầu một phiên trinh sát
  python run.py server          # Chỉ trung tâm chỉ huy (chờ UAV kết nối qua WebSocket)
  python run.py uav             # Chỉ UAV Node, kết nối tới trung tâm chỉ huy

Sau khi chạy, mở trình duyệt: http://127.0.0.1:8000   (API docs: /docs)
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    ap = argparse.ArgumentParser(description="UAV AI Rescue System")
    ap.add_argument("mode", nargs="?", default="local", choices=["local", "server", "uav"])
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--autostart", action="store_true", help="Tự bắt đầu phiên trinh sát khi khởi động")
    ap.add_argument("--server", default=None, help="URL WebSocket của trung tâm (chế độ uav)")
    ap.add_argument("--source", default=None, help="Ghi đè nguồn video (file / số webcam / URL)")
    ap.add_argument("--detector", default=None, choices=["auto", "yolo", "onnx", "hog", "simulated"])
    ap.add_argument("--model", default=None, help="Đường dẫn model .pt / .onnx")
    ap.add_argument("--token", default=None, help="Token xác thực UAV (chế độ uav). Ưu tiên dùng biến môi trường UAV_NODE_TOKEN")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    # Ghi đè cấu hình qua biến môi trường TRƯỚC khi nạp Settings
    if args.source:
        os.environ["UAV_VIDEO_SOURCE"] = args.source
    if args.detector:
        os.environ["UAV_DETECTOR"] = args.detector
    if args.token:
        os.environ["UAV_NODE_TOKEN"] = args.token
    if args.model:
        os.environ["UAV_MODEL_PATH"] = args.model

    from app.config import get_settings

    settings = get_settings()
    host = args.host or settings.host
    port = args.port or settings.port

    if args.mode == "uav":
        from app.uav_client import run_client

        url = args.server or f"ws://{host}:{port}/ws/uav"
        try:
            asyncio.run(run_client(url))
        except KeyboardInterrupt:
            pass
        return

    try:
        import uvicorn
        from app.main import create_app  # noqa: F401  (kiểm tra import sớm để báo lỗi rõ ràng)
    except ImportError as e:
        sys.exit(f"Thiếu thư viện: {e}. Hãy chạy: pip install -r requirements.txt")

    os.environ["UAV_APP_MODE"] = args.mode
    os.environ["UAV_AUTOSTART"] = "1" if args.autostart else "0"
    print(f"\n  UAV AI Rescue — Command Center ({args.mode})\n  ➜ Mở trình duyệt: http://{host}:{port}\n")
    uvicorn.run("app.main:create_app", factory=True, host=host, port=port, log_level=args.log_level.lower())


if __name__ == "__main__":
    main()
