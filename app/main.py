"""
Điểm khởi tạo ứng dụng FastAPI — Trung tâm chỉ huy cứu hộ.

Chế độ chạy:
  * local  (mặc định): UAV Node chạy chung tiến trình (luồng nền) — demo 1 lệnh.
  * server : chỉ chạy trung tâm chỉ huy, chờ UAV Node kết nối qua /ws/uav
             (chạy `python run.py uav` ở terminal/máy khác).

Chạy:  python run.py            (xem run.py)
       uvicorn app.main:app     (chế độ local)
"""
from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.api.websocket import RemoteNodeLink, UIConnectionManager
from app.config import Settings, get_settings
from app.database.database import Database
from app.database.repository import Repository
from app.services.detection_service import DetectionService
from app.services.events import EventBus
from app.services.mission_service import MissionService
from app.security import COOKIE_NAME, AuthConfig, extract_token
from app.services.uav_node import UAVNode

log = logging.getLogger("app")
STATIC_DIR = Path(__file__).resolve().parent / "ui" / "static"


def make_no_signal_jpeg(w: int = 960, h: int = 540) -> bytes:
    img = np.full((h, w, 3), 18, np.uint8)
    for y in range(0, h, 4):
        img[y:y + 1] = 24
    cv2.putText(img, "NO VIDEO SIGNAL", (w // 2 - 190, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (90, 90, 255), 2,
                cv2.LINE_AA)
    cv2.putText(img, "Start a reconnaissance session", (w // 2 - 175, h // 2 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (150, 150, 150), 1, cv2.LINE_AA)
    return cv2.imencode(".jpg", img)[1].tobytes()


class AppContext:
    """Gom mọi thành phần dùng chung của ứng dụng (dependency container đơn giản)."""

    def __init__(self, settings: Settings, mode: str = "local"):
        self.settings = settings
        self.mode = mode
        self.auth = AuthConfig.from_settings(settings)
        self.db = Database(settings.db_path)
        self.repo = Repository(self.db)
        self.bus = EventBus()
        self.detection = DetectionService(self.repo, self.bus, settings)
        self.detection.node_mode = mode
        self.missions = MissionService(self.repo, self.bus, settings, pose_getter=lambda: self.detection.latest_pose)
        self.ui = UIConnectionManager()
        self.bus.subscribe(self.ui.publish_threadsafe)
        self.no_signal_jpeg = make_no_signal_jpeg()
        self.node: UAVNode | None = None
        self.remote: RemoteNodeLink | None = None
        # Cấu hình cho phiên kế tiếp (có thể đổi qua giao diện Settings)
        self.runtime_config = {
            "video_source": settings.video_source, "detector_backend": settings.detector_backend,
            "model_path": settings.model_path, "conf_threshold": settings.conf_threshold,
            "iou_threshold": settings.iou_threshold, "imgsz": settings.imgsz, "device": settings.device,
            "half": settings.half, "frame_skip": settings.frame_skip, "loop": settings.loop_video,
            "preprocessing": {},
        }
        if mode == "local":
            self.node = UAVNode(settings, self.detection.ingest)
            self.detection.node_connected = True
            self.detection.send_command = lambda cmd: (self.node.handle_command(cmd), True)[1]
        else:
            self.remote = RemoteNodeLink(self.detection, self.bus, self.auth)
            self.detection.send_command = self.remote.send

    def live_state(self) -> dict:
        state = self.detection.live_state()
        state["active_missions"] = len(self.repo.list_missions(active_only=True))
        return state

    def start(self) -> None:
        n = self.repo.close_dangling_sessions()
        if n:
            log.info("Đóng %d phiên dang dở từ lần chạy trước", n)
        self.missions.start()
        if self.node:
            self.node.start()

    def stop(self) -> None:
        if self.detection.active_session_id is not None:
            self.detection.stop_session()
        if self.node:
            self.node.shutdown()
        self.missions.stop()
        self.db.close()


def create_app(mode: str | None = None, settings: Settings | None = None, autostart: bool | None = None) -> FastAPI:
    settings = settings or get_settings()
    mode = mode or os.getenv("UAV_APP_MODE", "local")
    autostart = autostart if autostart is not None else os.getenv("UAV_AUTOSTART", "0") == "1"
    ctx = AppContext(settings, mode)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ctx.ui.bind_loop(asyncio.get_running_loop())
        ctx.start()
        broadcaster = asyncio.create_task(ctx.ui.state_broadcaster(ctx))
        if autostart:
            ctx.detection.start_session(None, **ctx.runtime_config)
        try:
            yield
        finally:
            broadcaster.cancel()
            await asyncio.to_thread(ctx.stop)

    app = FastAPI(title="UAV AI Rescue — Command Center API", version="1.0.0", lifespan=lifespan,
                  description="Hệ thống UAV trinh sát cứu hộ sử dụng YOLOv8. Dữ liệu GPS là MÔ PHỎNG nếu không có UAV thật.")
    app.state.ctx = ctx
    if not (ctx.auth.operator_enabled or ctx.auth.node_enabled) and settings.host not in ("127.0.0.1", "localhost", "::1"):
        log.warning("CẢNH BÁO: server mở ra mạng (%s) nhưng KHÔNG có xác thực. Đặt UAV_API_TOKEN / UAV_NODE_TOKEN.", settings.host)
    # Cho phép giao diện chạy ở cổng khác (vd khi phát triển frontend riêng)
    app.add_middleware(CORSMiddleware, allow_origins=os.getenv("UAV_CORS_ORIGINS", "*").split(","),
                       allow_methods=["*"], allow_headers=["*"])
    app.include_router(router)

    @app.websocket("/ws/ui")
    async def ws_ui(ws: WebSocket):
        if not ctx.auth.check_operator(extract_token(ws.headers, ws.cookies)):
            await ws.close(code=1008)  # từ chối ngay khi bắt tay (trình duyệt thấy 403)
            return
        await ctx.ui.handle(ws, ctx)

    @app.websocket("/ws/uav")
    async def ws_uav(ws: WebSocket):
        if ctx.remote is None:
            await ws.accept()
            await ws.send_json({"type": "reject", "reason": "Server đang chạy chế độ local (UAV tích hợp)"})
            await ws.close()
            return
        await ctx.remote.handle(ws)

    @app.get("/", include_in_schema=False)
    def index(request: Request, token: str | None = None):
        resp = FileResponse(STATIC_DIR / "index.html")
        # Mở /?token=... một lần: nếu đúng thì đặt cookie để giao diện gọi API/WebSocket được
        if token and ctx.auth.operator_enabled and ctx.auth.check_operator(token):
            resp.set_cookie(COOKIE_NAME, token, httponly=True, samesite="strict", max_age=12 * 3600)
        return resp

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


# `uvicorn app.main:app` sẽ dùng biến này (tạo lười để import module không tốn tài nguyên)
def __getattr__(name):
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
