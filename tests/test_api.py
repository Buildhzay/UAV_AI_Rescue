"""
Kiểm thử REST API + WebSocket của trung tâm chỉ huy.

Cần `fastapi` và `httpx` (xem requirements.txt). Nếu chưa cài, các test này tự động bị bỏ qua
(skip) thay vì báo lỗi, để phần còn lại của bộ test vẫn chạy được.

Mọi test chạy ở chế độ "server" (không tạo luồng UAV) với CSDL tạm, nên không đụng tới data/ thật.
"""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402

LAT, LON = 16.4637, 107.5909


@pytest.fixture
def client(settings):
    app = create_app(mode="server", settings=settings, autostart=False)
    with TestClient(app) as c:
        yield c


@pytest.fixture
def victim_id(client):
    """Tạo sẵn 1 phiên + 1 nạn nhân (dữ liệu mô phỏng) trực tiếp qua repository."""
    repo = client.app.state.ctx.repo
    sid = repo.create_session("api-test", "demo.mp4", "simulated", "sim", "sim", LAT, LON)
    vid, _is_new = repo.upsert_victim(sid, 1, 0.9, LAT, LON, 2.0, "ground_projection", True)
    return vid


def test_health_and_index(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["ok"] is True and r.json()["mode"] == "server"
    assert client.get("/").status_code == 200


def test_status_and_config_shape(client):
    assert isinstance(client.get("/api/status").json(), dict)
    cfg = client.get("/api/config").json()
    assert "backends" in cfg and "payloads" in cfg and "runtime" in cfg


def test_config_update_validates_range(client):
    assert client.put("/api/config", json={"conf_threshold": 0.5}).status_code == 200
    assert client.put("/api/config", json={"conf_threshold": 5}).status_code == 422


def test_stop_without_session_is_409(client):
    assert client.post("/api/sessions/stop").status_code == 409


def test_payload_catalog_has_four_items(client):
    items = client.get("/api/payloads").json()["items"]
    assert len(items) == 4


def test_unknown_victim_is_404(client):
    assert client.get("/api/victims/9999").status_code == 404
    assert client.patch("/api/victims/9999", json={"status": "confirmed"}).status_code == 404


def test_update_victim_rejects_invalid_status(client, victim_id):
    assert client.patch(f"/api/victims/{victim_id}", json={"status": "bogus"}).status_code == 422


def test_mission_requires_confirmation_then_succeeds(client, victim_id):
    code = next(iter(client.get("/api/payloads").json()["items"]))["code"]
    body = {"victim_id": victim_id, "payload": [code]}
    # Chưa xác nhận nạn nhân => bị từ chối, không tạo nhiệm vụ
    assert client.post("/api/missions", json=body).status_code == 422
    assert client.get("/api/missions").json() == []
    ok = client.post("/api/missions", json={**body, "confirm_victim": True})
    assert ok.status_code == 201
    assert len(client.get("/api/missions").json()) == 1


def test_mission_invalid_payload_is_422(client, victim_id):
    r = client.post("/api/missions", json={"victim_id": victim_id, "payload": ["khong_ton_tai"],
                                           "confirm_victim": True})
    assert r.status_code == 422


def test_mission_empty_payload_is_rejected_by_schema(client, victim_id):
    assert client.post("/api/missions", json={"victim_id": victim_id, "payload": []}).status_code == 422


def test_stats_and_performance_endpoints(client):
    assert client.get("/api/stats").status_code == 200
    assert isinstance(client.get("/api/performance").json(), list)
    assert isinstance(client.get("/api/alerts").json(), list)


def test_websocket_ui_connects(client):
    with client.websocket_connect("/ws/ui") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "hello" and "state" in msg


def test_uav_websocket_rejected_in_local_mode(settings):
    app = create_app(mode="local", settings=settings, autostart=False)
    with TestClient(app) as c, c.websocket_connect("/ws/uav") as ws:
        assert ws.receive_json()["type"] == "reject"


# ============================================================ xác thực token + frame nhị phân
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from app.protocol import pack_frame  # noqa: E402

JPEG = b"\xff\xd8\xff\xe0binaryframe\xff\xd9"


@pytest.fixture
def secured(settings):
    settings.api_token = "op-token"
    settings.node_token = "uav-token"
    app = create_app(mode="server", settings=settings, autostart=False)
    with TestClient(app) as c:
        yield c


def test_auth_disabled_by_default(client):
    assert client.get("/api/status").status_code == 200


def test_rest_requires_token_except_health(secured):
    assert secured.get("/api/health").status_code == 200
    r = secured.get("/api/status")
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    assert secured.post("/api/sessions/stop").status_code == 401           # endpoint điều khiển cũng bị chặn
    assert secured.get("/api/status", headers={"Authorization": "Bearer sai"}).status_code == 401
    assert secured.get("/api/status", headers={"Authorization": "Bearer op-token"}).status_code == 200
    assert secured.get("/api/status", headers={"X-API-Key": "op-token"}).status_code == 200
    # token của UAV KHÔNG dùng được cho API người vận hành
    assert secured.get("/api/status", headers={"Authorization": "Bearer uav-token"}).status_code == 401


def test_index_token_sets_cookie_for_browser(secured):
    r = secured.get("/?token=sai")
    assert "uav_token" not in r.headers.get("set-cookie", "")
    assert secured.get("/api/status").status_code == 401
    r = secured.get("/?token=op-token")
    cookie = r.headers["set-cookie"].lower()
    assert "uav_token=op-token" in cookie and "httponly" in cookie and "samesite=strict" in cookie
    assert secured.get("/api/status").status_code == 200                    # cookie được TestClient giữ lại


def test_ui_websocket_requires_token(secured):
    with pytest.raises(WebSocketDisconnect):
        with secured.websocket_connect("/ws/ui"):
            pass
    with secured.websocket_connect("/ws/ui", headers={"Authorization": "Bearer op-token"}) as ws:
        assert ws.receive_json()["type"] == "hello"


@pytest.mark.parametrize("hello", [{"type": "hello"}, {"type": "hello", "token": "sai"},
                                   {"type": "hello", "token": "op-token"}])
def test_uav_websocket_rejects_missing_or_wrong_token(secured, hello):
    with secured.websocket_connect("/ws/uav") as ws:
        ws.send_json(hello)
        assert ws.receive_json()["type"] == "reject"
    assert secured.app.state.ctx.detection.node_connected is False


def test_uav_binary_frame_reaches_command_center(secured):
    ctx = secured.app.state.ctx
    ctx.detection.start_session("bin", **ctx.runtime_config)
    sid = ctx.detection.active_session_id
    with secured.websocket_connect("/ws/uav") as ws:
        ws.send_json({"type": "hello", "node_id": "UAV-01", "session_id": sid, "token": "uav-token"})
        ws.send_bytes(pack_frame(sid, 1, JPEG, 0.0))
        ws.send_bytes(b"rac khong phai frame")           # frame hỏng: bị bỏ qua, kết nối vẫn sống
        ws.send_json({"type": "ping"})
        while ws.receive_json()["type"] != "pong":        # pong => các thông điệp trước đã được xử lý xong
            pass
        assert ctx.detection.latest_jpeg == JPEG
        assert ctx.detection.frame_seq == 1


def test_uav_without_auth_still_works_with_binary_and_legacy_base64(client):
    import base64
    ctx = client.app.state.ctx
    ctx.detection.start_session("legacy", **ctx.runtime_config)
    sid = ctx.detection.active_session_id
    with client.websocket_connect("/ws/uav") as ws:
        ws.send_json({"type": "hello", "node_id": "UAV-01", "session_id": sid})
        ws.send_json({"type": "frame", "session_id": sid, "jpeg": base64.b64encode(JPEG).decode()})
        ws.send_bytes(pack_frame(sid, 2, JPEG + b"2"))
        ws.send_json({"type": "ping"})
        while ws.receive_json()["type"] != "pong":
            pass
        assert ctx.detection.frame_seq == 2 and ctx.detection.latest_jpeg == JPEG + b"2"


def test_public_config_never_exposes_tokens(secured):
    body = secured.get("/api/config", headers={"X-API-Key": "op-token"}).text
    assert "op-token" not in body and "uav-token" not in body
