"""Giao thức nhị phân cho frame video và xác thực token (không cần FastAPI)."""
import base64
import json

import numpy as np
import pytest

from app.protocol import (HEADER_SIZE, ProtocolError, decode_ws_message, jpeg_to_bytes, pack_frame, unpack_frame)
from app.security import AuthConfig, COOKIE_NAME, extract_token, token_matches

JPEG = b"\xff\xd8\xff\xe0fakejpegdata\xff\xd9"


# ------------------------------------------------------------------ giao thức frame
def test_pack_unpack_roundtrip():
    data = pack_frame(7, 123, JPEG, 1.5)
    assert len(data) == HEADER_SIZE + len(JPEG)
    msg = unpack_frame(data)
    assert msg == {"type": "frame", "session_id": 7, "frame_index": 123, "ts": 1.5, "jpeg": JPEG}


def test_no_session_maps_to_none():
    assert unpack_frame(pack_frame(None, 0, JPEG))["session_id"] is None


def test_binary_is_smaller_than_base64_json():
    old = json.dumps({"type": "frame", "session_id": 1, "frame_index": 1,
                      "jpeg": base64.b64encode(JPEG * 500).decode()})
    new = pack_frame(1, 1, JPEG * 500)
    assert len(new) < len(old) * 0.76          # ~25% nhỏ hơn (bỏ base64 +33%)


@pytest.mark.parametrize("bad", [b"", b"short", b"XXXX" + b"\0" * 40, pack_frame(1, 1, JPEG)[:HEADER_SIZE]])
def test_unpack_rejects_garbage(bad):
    with pytest.raises(ProtocolError):
        unpack_frame(bad)


def test_unpack_rejects_unknown_version():
    data = bytearray(pack_frame(1, 1, JPEG))
    data[4] = 99
    with pytest.raises(ProtocolError):
        unpack_frame(bytes(data))


def test_pack_rejects_empty():
    with pytest.raises(ProtocolError):
        pack_frame(1, 1, b"")


def test_unpack_rejects_oversized_frame():
    with pytest.raises(ProtocolError):
        unpack_frame(pack_frame(1, 1, JPEG) + b"x" * (8 * 1024 * 1024))


def test_decode_ws_message_variants():
    assert decode_ws_message({"text": '{"type": "ping"}'}) == {"type": "ping"}
    assert decode_ws_message({"bytes": pack_frame(2, 5, JPEG)})["frame_index"] == 5
    assert decode_ws_message({"text": "không phải json"}) is None
    assert decode_ws_message({"text": "[1,2]"}) is None            # JSON hợp lệ nhưng không phải object
    assert decode_ws_message({"bytes": b"rac"}) is None             # frame hỏng không làm sập kết nối
    assert decode_ws_message({}) is None


def test_jpeg_to_bytes_accepts_bytes_and_legacy_base64():
    assert jpeg_to_bytes(JPEG) == JPEG
    assert jpeg_to_bytes(base64.b64encode(JPEG).decode()) == JPEG
    assert jpeg_to_bytes("***không phải base64***") is None
    assert jpeg_to_bytes(None) is None and jpeg_to_bytes("") is None


# ------------------------------------------------------------------ xác thực
def test_token_disabled_allows_everything():
    assert token_matches("", None) and token_matches("", "bất kỳ")


def test_token_matches_strict():
    assert token_matches("s3cret", "s3cret")
    assert not token_matches("s3cret", None)
    assert not token_matches("s3cret", "")
    assert not token_matches("s3cret", "s3cret ")
    assert not token_matches("s3cret", "S3CRET")


def test_unicode_token_does_not_crash():
    assert token_matches("mật-khẩu", "mật-khẩu") and not token_matches("mật-khẩu", "mat-khau")


def test_extract_token_sources_and_priority():
    assert extract_token({"authorization": "Bearer abc"}) == "abc"
    assert extract_token({"Authorization": "bearer  abc "}) == "abc"
    assert extract_token({"x-api-key": "k1"}) == "k1"
    assert extract_token({}, {COOKIE_NAME: "ck"}) == "ck"
    assert extract_token({"authorization": "Bearer abc"}, {COOKIE_NAME: "ck"}) == "abc"
    assert extract_token({"authorization": "Basic xyz"}) is None
    assert extract_token({}) is None


def test_auth_config_node_token_falls_back_to_api_token():
    class S:
        api_token, node_token = "op", ""
    cfg = AuthConfig.from_settings(S())
    assert cfg.operator_enabled and cfg.node_enabled
    assert cfg.check_node("op") and not cfg.check_node("x")
    class S2:
        api_token, node_token = "op", "uav"
    cfg2 = AuthConfig.from_settings(S2())
    assert cfg2.check_node("uav") and not cfg2.check_node("op") and cfg2.check_operator("op")


def test_auth_disabled_by_default(settings):
    cfg = AuthConfig.from_settings(settings)
    assert not cfg.operator_enabled and not cfg.node_enabled


def test_tokens_never_leak_through_public_settings(settings):
    settings.api_token = "TOP-SECRET-1"
    settings.node_token = "TOP-SECRET-2"
    dumped = json.dumps(settings.to_public_dict())
    assert "TOP-SECRET" not in dumped
    assert "TOP-SECRET" not in repr(settings)


# ------------------------------------------------------------------ tích hợp service / node
def test_service_accepts_bytes_and_legacy_base64_frames(repo, settings):
    from app.services.detection_service import DetectionService
    from app.services.events import EventBus
    svc = DetectionService(repo, EventBus(), settings)
    svc.start_session("t", video_source="v.mp4", detector_backend="simulated")
    sid = svc.active_session_id
    svc.ingest({"type": "frame", "session_id": sid, "jpeg": JPEG})
    assert svc.latest_jpeg == JPEG and svc.frame_seq == 1
    other = JPEG + b"x"
    svc.ingest({"type": "frame", "session_id": sid, "jpeg": base64.b64encode(other).decode()})
    assert svc.latest_jpeg == other and svc.frame_seq == 2
    svc.ingest({"type": "frame", "session_id": sid, "jpeg": "###"})          # hỏng → bỏ qua
    svc.ingest({"type": "frame", "session_id": sid + 99, "jpeg": JPEG})      # sai phiên → bỏ qua
    assert svc.frame_seq == 2


def test_encode_jpeg_bytes_is_real_jpeg():
    from app.services.uav_node import encode_jpeg_bytes
    out = encode_jpeg_bytes(np.full((32, 32, 3), 120, np.uint8))
    assert out[:2] == b"\xff\xd8" and out[-2:] == b"\xff\xd9"
