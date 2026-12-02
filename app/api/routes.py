"""
REST API của trung tâm chỉ huy (tài liệu tương tác tự sinh tại /docs).
"""
from __future__ import annotations

import asyncio
import io
import time
from typing import Literal

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from app.core.detector import available_backends
from app.core.image_preprocessing import PreprocessConfig
from app.core.rescue_simulator import MAX_PAYLOAD_KG, PAYLOAD_CATALOG, MissionValidationError
from app.core.video_source import list_video_files
from app.security import extract_token

PUBLIC_PATHS = {"/api/health"}  # chỉ health check không cần token


def require_operator(request: Request) -> None:
    """Bảo vệ mọi endpoint /api/* khi đặt UAV_API_TOKEN (Bearer / X-API-Key / cookie)."""
    if request.url.path in PUBLIC_PATHS:
        return
    auth = request.app.state.ctx.auth
    if not auth.check_operator(extract_token(request.headers, request.cookies)):
        raise HTTPException(401, "Thiếu hoặc sai token", headers={"WWW-Authenticate": "Bearer"})


router = APIRouter(prefix="/api", dependencies=[Depends(require_operator)])


def ctx_of(request: Request):
    return request.app.state.ctx


# ============================================================ schemas
class SessionStartRequest(BaseModel):
    name: str | None = Field(None, max_length=120)
    video_source: str | None = Field(None, max_length=500)
    detector_backend: Literal["auto", "yolo", "onnx", "hog", "simulated"] | None = None
    model_path: str | None = Field(None, max_length=500)
    loop: bool | None = None
    notes: str | None = Field(None, max_length=1000)


class VictimUpdateRequest(BaseModel):
    status: Literal["detected", "confirmed", "false_positive", "rescued"] | None = None
    priority: Literal["low", "medium", "high", "critical"] | None = None
    verified_lat: float | None = Field(None, ge=-90, le=90)
    verified_lon: float | None = Field(None, ge=-180, le=180)
    notes: str | None = Field(None, max_length=1000)


class MissionCreateRequest(BaseModel):
    victim_id: int
    payload: list[str] = Field(..., min_length=1, max_length=4)
    note: str | None = Field(None, max_length=500)
    confirm_victim: bool = False


class MissionStatusRequest(BaseModel):
    status: Literal["en_route", "dropping", "delivered", "completed", "cancelled", "failed"]
    message: str | None = Field(None, max_length=500)


class ConfigUpdateRequest(BaseModel):
    # Áp dụng NGAY cho phiên đang chạy
    conf_threshold: float | None = Field(None, ge=0.01, le=0.99)
    iou_threshold: float | None = Field(None, ge=0.05, le=0.95)
    frame_skip: int | None = Field(None, ge=1, le=10)
    preprocessing: dict | None = None
    # Áp dụng cho phiên KẾ TIẾP
    video_source: str | None = Field(None, max_length=500)
    detector_backend: Literal["auto", "yolo", "onnx", "hog", "simulated"] | None = None
    model_path: str | None = Field(None, max_length=500)
    imgsz: int | None = Field(None, ge=160, le=1920)
    device: str | None = Field(None, max_length=20)
    half: bool | None = None
    loop: bool | None = None


# ============================================================= system
@router.get("/health")
def health(request: Request):
    ctx = ctx_of(request)
    return {"ok": True, "ts": time.time(), "mode": ctx.mode, "node_connected": ctx.detection.node_connected}


@router.get("/status")
def status(request: Request):
    return ctx_of(request).live_state()


@router.get("/config")
def get_config(request: Request):
    ctx = ctx_of(request)
    return {"runtime": ctx.runtime_config, "backends": available_backends(),
            "videos": list_video_files(ctx.settings.data_dir / "videos"),
            "preprocessing_defaults": PreprocessConfig().to_dict(),
            "payloads": [p.__dict__ for p in PAYLOAD_CATALOG.values()], "max_payload_kg": MAX_PAYLOAD_KG,
            "settings": {k: v for k, v in ctx.settings.to_public_dict().items()
                         if k in ("uav_start_lat", "uav_start_lon", "uav_altitude_m", "uav_speed_mps",
                                  "camera_hfov_deg", "gimbal_pitch_deg", "mission_time_scale")}}


@router.put("/config")
def update_config(body: ConfigUpdateRequest, request: Request):
    ctx = ctx_of(request)
    data = body.model_dump(exclude_none=True)
    if "preprocessing" in data:
        data["preprocessing"] = PreprocessConfig.from_dict(data["preprocessing"]).to_dict()
    ctx.runtime_config.update(data)
    live = {k: data[k] for k in ("conf_threshold", "iou_threshold", "frame_skip", "preprocessing") if k in data}
    applied_live = False
    if live and ctx.detection.active_session_id is not None:
        applied_live = ctx.detection.send_command({"type": "set_params", **live})
    return {"runtime": ctx.runtime_config, "applied_live": applied_live}


# =========================================================== sessions
@router.post("/sessions/start")
def start_session(body: SessionStartRequest, request: Request):
    ctx = ctx_of(request)
    params = dict(ctx.runtime_config)
    params.update(body.model_dump(exclude_none=True, exclude={"name", "notes"}))
    return ctx.detection.start_session(body.name, notes=body.notes, **params)


@router.post("/sessions/stop")
def stop_session(request: Request):
    s = ctx_of(request).detection.stop_session()
    if s is None:
        raise HTTPException(409, "Không có phiên nào đang hoạt động")
    return s


@router.get("/sessions")
def list_sessions(request: Request, limit: int = Query(50, ge=1, le=500)):
    return ctx_of(request).repo.list_sessions(limit)


@router.get("/sessions/{session_id}")
def get_session(session_id: int, request: Request):
    ctx = ctx_of(request)
    s = ctx.repo.get_session(session_id)
    if not s:
        raise HTTPException(404, "Không tìm thấy phiên")
    s["stats"] = ctx.repo.dashboard_stats(session_id)
    return s


@router.get("/sessions/{session_id}/telemetry")
def session_telemetry(session_id: int, request: Request, limit: int = Query(2000, ge=1, le=20000)):
    return ctx_of(request).repo.list_telemetry(session_id, limit)


@router.get("/sessions/{session_id}/export.csv")
def export_session(session_id: int, request: Request):
    """Xuất danh sách nạn nhân của phiên ra CSV (dùng Pandas)."""
    ctx = ctx_of(request)
    if not ctx.repo.get_session(session_id):
        raise HTTPException(404, "Không tìm thấy phiên")
    df = pd.DataFrame(ctx.repo.list_victims(session_id, limit=10000))
    if not df.empty:
        for col in ("first_seen", "last_seen", "verified_at"):
            df[col] = pd.to_datetime(df[col], unit="s", errors="coerce")
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return Response(buf.getvalue().encode("utf-8-sig"), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="session_{session_id}_victims.csv"'})


@router.get("/flight-path")
def flight_path(request: Request):
    return ctx_of(request).detection.flight_path


# ============================================================== video
@router.post("/video/{action}")
def video_control(action: Literal["play", "pause"], request: Request):
    ctx = ctx_of(request)
    if ctx.detection.active_session_id is None:
        raise HTTPException(409, "Chưa có phiên trinh sát nào đang chạy")
    ok = ctx.detection.send_command({"type": action})
    return {"ok": ok, "action": action}


@router.get("/video/frame.jpg")
def video_frame(request: Request):
    ctx = ctx_of(request)
    data = ctx.detection.latest_jpeg if ctx.detection.active_session_id else None
    return Response(data or ctx.no_signal_jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/video/stream")
async def video_stream(request: Request):
    """Luồng MJPEG: dùng trực tiếp trong thẻ <img src="/api/video/stream">."""
    ctx = ctx_of(request)
    boundary = "frame"

    async def gen():
        last_seq, last_sent = -1, 0.0
        while True:
            if await request.is_disconnected():
                break
            det = ctx.detection
            now = time.monotonic()
            if det.active_session_id and det.latest_jpeg and det.frame_seq != last_seq:
                last_seq, data = det.frame_seq, det.latest_jpeg
            elif now - last_sent > 1.0:
                data = det.latest_jpeg if det.active_session_id and det.latest_jpeg else ctx.no_signal_jpeg
            else:
                await asyncio.sleep(0.03)
                continue
            last_sent = now
            yield (b"--" + boundary.encode() + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
            await asyncio.sleep(0.03)

    return StreamingResponse(gen(), media_type=f"multipart/x-mixed-replace; boundary={boundary}")


# ============================================================ victims
def _default_session(ctx, session_id: int | None) -> int | None:
    if session_id is not None:
        return session_id
    if ctx.detection.active_session_id is not None:
        return ctx.detection.active_session_id
    sessions = ctx.repo.list_sessions(1)
    return sessions[0]["id"] if sessions else None


@router.get("/victims")
def list_victims(request: Request, session_id: int | None = None, status: str | None = None,
                 all_sessions: bool = False):
    ctx = ctx_of(request)
    sid = None if all_sessions else _default_session(ctx, session_id)
    if sid is None and not all_sessions:
        return []
    live = {v["victim_id"] for v in ctx.detection.live_victims.values()}
    rows = ctx.repo.list_victims(sid, status)
    for r in rows:
        r["is_live"] = r["id"] in live
    return rows


@router.get("/victims/{victim_id}")
def get_victim(victim_id: int, request: Request):
    v = ctx_of(request).repo.get_victim(victim_id)
    if not v:
        raise HTTPException(404, "Không tìm thấy nạn nhân")
    return v


@router.patch("/victims/{victim_id}")
def update_victim(victim_id: int, body: VictimUpdateRequest, request: Request):
    ctx = ctx_of(request)
    if not ctx.repo.get_victim(victim_id):
        raise HTTPException(404, "Không tìm thấy nạn nhân")
    try:
        v = ctx.repo.update_victim(victim_id, **body.model_dump(exclude_none=True))
    except ValueError as e:
        raise HTTPException(422, str(e))
    if body.priority is not None:
        ctx.detection.mark_priority(victim_id, body.priority in ("high", "critical"))
    ctx.bus.publish("victim_update", v)
    return v


@router.get("/victims/{victim_id}/detections")
def victim_detections(victim_id: int, request: Request, limit: int = Query(200, ge=1, le=5000)):
    return ctx_of(request).repo.list_detections(victim_id=victim_id, limit=limit)


@router.get("/victims/{victim_id}/snapshot")
def victim_snapshot(victim_id: int, request: Request):
    p = ctx_of(request).detection.snapshot_path(victim_id)
    if p is None:
        raise HTTPException(404, "Chưa có ảnh")
    return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


# =========================================================== missions
@router.get("/payloads")
def payloads():
    return {"items": [p.__dict__ for p in PAYLOAD_CATALOG.values()], "max_payload_kg": MAX_PAYLOAD_KG}


@router.get("/missions")
def list_missions(request: Request, session_id: int | None = None, active_only: bool = False):
    ctx = ctx_of(request)
    return ctx.missions.with_progress(ctx.repo.list_missions(session_id, active_only))


@router.post("/missions", status_code=201)
def create_mission(body: MissionCreateRequest, request: Request):
    ctx = ctx_of(request)
    try:
        return ctx.missions.create(body.victim_id, body.payload, body.note, body.confirm_victim)
    except MissionValidationError as e:
        raise HTTPException(422, str(e))


@router.post("/missions/{mission_id}/launch")
def launch_mission(mission_id: int, request: Request):
    try:
        return ctx_of(request).missions.launch(mission_id)
    except MissionValidationError as e:
        raise HTTPException(409, str(e))


@router.post("/missions/{mission_id}/status")
def mission_status(mission_id: int, body: MissionStatusRequest, request: Request):
    try:
        return ctx_of(request).missions.set_status(mission_id, body.status, body.message)
    except MissionValidationError as e:
        raise HTTPException(409, str(e))


# ======================================================== performance
@router.get("/performance")
def performance(request: Request, kind: str | None = None, limit: int = Query(200, ge=1, le=2000)):
    return ctx_of(request).repo.list_performance(kind, limit)


@router.get("/alerts")
def alerts(request: Request, limit: int = Query(50, ge=1, le=200)):
    return list(ctx_of(request).bus.recent_alerts)[-limit:][::-1]


@router.get("/stats")
def stats(request: Request, session_id: int | None = None):
    ctx = ctx_of(request)
    return ctx.repo.dashboard_stats(session_id)
