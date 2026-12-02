"""
Giao thức truyền UAV ↔ trung tâm chỉ huy (thuần Python, không phụ thuộc FastAPI nên dễ kiểm thử).

  * Thông điệp điều khiển/kết quả AI (detections, status, hello...) : WebSocket TEXT, JSON.
  * Frame video                                                    : WebSocket BINARY, tiêu đề cố định
    21 byte + dữ liệu JPEG thô. Bỏ base64 (+33% dung lượng) và bỏ JSON encode/decode cho ảnh.

Tiêu đề frame (little-endian):  magic "UAVF" (4) | version u8 | session_id u32 | frame_index u32 | ts f64
(session_id = 0 nghĩa là chưa có phiên). Ảnh crop nạn nhân vẫn là base64 trong JSON vì nhỏ và hiếm.
"""
from __future__ import annotations

import base64
import json
import logging
import struct

log = logging.getLogger("protocol")

FRAME_MAGIC = b"UAVF"
FRAME_VERSION = 1
_HEADER = struct.Struct("<4sBIId")
HEADER_SIZE = _HEADER.size
MAX_JPEG_BYTES = 8 * 1024 * 1024


class ProtocolError(ValueError):
    pass


def pack_frame(session_id: int | None, frame_index: int, jpeg: bytes, ts: float = 0.0) -> bytes:
    if not isinstance(jpeg, (bytes, bytearray)) or not jpeg:
        raise ProtocolError("Dữ liệu JPEG rỗng")
    if len(jpeg) > MAX_JPEG_BYTES:
        raise ProtocolError("Frame quá lớn")
    return _HEADER.pack(FRAME_MAGIC, FRAME_VERSION, int(session_id or 0), int(frame_index) & 0xFFFFFFFF, float(ts)) + bytes(jpeg)


def unpack_frame(data: bytes) -> dict:
    """Giải mã frame nhị phân thành dict giống thông điệp JSON cũ (jpeg là bytes)."""
    if len(data) <= HEADER_SIZE:
        raise ProtocolError("Frame quá ngắn")
    if len(data) - HEADER_SIZE > MAX_JPEG_BYTES:
        raise ProtocolError("Frame quá lớn")
    magic, version, sid, idx, ts = _HEADER.unpack_from(data)
    if magic != FRAME_MAGIC:
        raise ProtocolError("Sai magic của frame")
    if version != FRAME_VERSION:
        raise ProtocolError(f"Phiên bản giao thức không hỗ trợ: {version}")
    return {"type": "frame", "session_id": sid or None, "frame_index": idx, "ts": ts, "jpeg": bytes(data[HEADER_SIZE:])}


def decode_ws_message(message: dict) -> dict | None:
    """
    Chuyển thông điệp thô của `ws.receive()` (Starlette: {"text": ...} hoặc {"bytes": ...}) thành dict.
    Trả None nếu hỏng (đã ghi log) để vòng lặp bỏ qua thay vì làm sập kết nối.
    """
    try:
        if message.get("bytes") is not None:
            return unpack_frame(message["bytes"])
        if message.get("text") is not None:
            msg = json.loads(message["text"])
            return msg if isinstance(msg, dict) else None
    except (ProtocolError, json.JSONDecodeError, UnicodeDecodeError) as e:
        log.debug("Bỏ qua thông điệp hỏng: %s", e)
    return None


def jpeg_to_bytes(value) -> bytes | None:
    """Chấp nhận JPEG dạng bytes (giao thức mới / chế độ local) hoặc chuỗi base64 (cũ)."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, str) and value:
        try:
            return base64.b64decode(value, validate=True)
        except ValueError:
            return None
    return None
