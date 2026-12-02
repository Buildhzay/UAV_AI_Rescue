"""
Module 7 — Real-time Communication (WebSocket).

Hai kênh WebSocket:

  /ws/ui   Trung tâm chỉ huy → Giao diện: đẩy sự kiện (nạn nhân mới, cảnh báo,
           nhiệm vụ...) và trạng thái tổng hợp mỗi 0.5 giây.
           Client gửi "ping" → server trả "pong" (heartbeat).

  /ws/uav  UAV Node (tiến trình riêng) ↔ Trung tâm: UAV gửi kết quả AI/telemetry/
           frame; trung tâm gửi lệnh. Có xử lý mất kết nối & khôi phục:
             - Lệnh start_session được giữ lại khi UAV chưa kết nối và gửi bù
               ngay khi UAV kết nối.
             - Khi UAV kết nối lại, so khớp session để tiếp tục hoặc khởi động lại.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time

from fastapi import WebSocket, WebSocketDisconnect

from app.protocol import decode_ws_message
from app.security import AuthConfig

log = logging.getLogger("websocket")


class UIConnectionManager:
    """Quản lý các client giao diện. Mỗi client có hàng đợi riêng để client chậm không làm nghẽn client khác."""

    def __init__(self):
        self.clients: set[asyncio.Queue] = set()
        self.loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    def publish_threadsafe(self, event: dict) -> None:
        """Gọi được từ bất kỳ thread nào (vd luồng xử lý video)."""
        if self.loop is None or self.loop.is_closed():
            return
        try:
            self.loop.call_soon_threadsafe(self._fanout, event)
        except RuntimeError:  # loop đã đóng khi tắt server
            pass

    def _fanout(self, event: dict) -> None:
        for q in list(self.clients):
            if q.full():
                try:
                    q.get_nowait()  # bỏ sự kiện cũ nhất cho client chậm
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(event)

    async def handle(self, ws: WebSocket, ctx) -> None:
        await ws.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=300)
        self.clients.add(q)
        try:
            await ws.send_json({"type": "hello", "ts": time.time(),
                                "alerts": list(ctx.bus.recent_alerts)[-30:],
                                "state": ctx.live_state()})
            sender = asyncio.create_task(self._sender(ws, q))
            receiver = asyncio.create_task(self._receiver(ws))
            done, pending = await asyncio.wait({sender, receiver}, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            for t in done:  # lấy exception ra để asyncio không cảnh báo "never retrieved"
                if not t.cancelled() and t.exception() and not isinstance(t.exception(), WebSocketDisconnect):
                    log.debug("UI websocket task lỗi: %s", t.exception())
        except WebSocketDisconnect:
            pass
        except Exception as e:  # lỗi mạng bất kỳ: đóng kết nối, client sẽ tự kết nối lại
            log.debug("UI websocket đóng: %s", e)
        finally:
            self.clients.discard(q)

    async def _sender(self, ws: WebSocket, q: asyncio.Queue) -> None:
        while True:
            event = await q.get()
            await ws.send_json(event)

    async def _receiver(self, ws: WebSocket) -> None:
        while True:
            msg = await ws.receive_text()
            if msg == "ping":
                await ws.send_json({"type": "pong", "ts": time.time()})

    async def state_broadcaster(self, ctx, interval: float = 0.5) -> None:
        """Đẩy trạng thái tổng hợp định kỳ cho mọi client."""
        while True:
            await asyncio.sleep(interval)
            if not self.clients:
                continue
            try:
                state = await asyncio.to_thread(ctx.live_state)
                self._fanout({"type": "state", "ts": time.time(), "data": state})
            except Exception:
                log.exception("Lỗi tạo state")


class RemoteNodeLink:
    """Liên kết tới UAV Node chạy ở tiến trình khác qua /ws/uav."""

    def __init__(self, service, bus, auth: AuthConfig | None = None):
        self.service = service
        self.bus = bus
        self.auth = auth or AuthConfig()
        self.queue: asyncio.Queue | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.connected = False
        self.pending_start: dict | None = None
        self.last_start: dict | None = None

    def send(self, cmd: dict) -> bool:
        """Gửi lệnh tới UAV (thread-safe). Trả False nếu UAV chưa kết nối."""
        if cmd.get("type") == "start_session":
            self.last_start = cmd
        if cmd.get("type") == "stop_session":
            self.last_start = None
            self.pending_start = None
        if not self.connected or self.queue is None or self.loop is None:
            if cmd.get("type") == "start_session":
                self.pending_start = cmd
            return False
        self.loop.call_soon_threadsafe(self.queue.put_nowait, cmd)
        return True

    async def handle(self, ws: WebSocket) -> None:
        await ws.accept()
        if self.connected:
            await ws.send_json({"type": "reject", "reason": "Đã có một UAV khác kết nối"})
            await ws.close()
            return
        first = None
        if self.auth.node_enabled:
            # Token nằm trong thông điệp `hello` ĐẦU TIÊN (không đặt trong URL để khỏi lộ vào log)
            first = await self._authenticate(ws)
            if first is None:
                return
        self.loop = asyncio.get_running_loop()
        self.queue = asyncio.Queue()
        self.connected = True
        self.service.node_connected = True
        self.bus.publish("link", {"connected": True}, "success", "UAV đã kết nối tới trung tâm chỉ huy")
        sender = asyncio.create_task(self._sender(ws))
        try:
            while True:
                if first is not None:
                    msg, first = first, None
                else:
                    raw = await ws.receive()
                    if raw.get("type") == "websocket.disconnect":
                        break
                    msg = decode_ws_message(raw)  # text → JSON, binary → frame video
                    if msg is None:
                        continue
                if msg.get("type") == "hello":
                    self._on_hello(msg)
                elif msg.get("type") == "ping":
                    await self.queue.put({"type": "pong", "ts": time.time()})
                    continue
                # Ghi CSDL trong thread riêng để không chặn event loop
                await asyncio.to_thread(self.service.ingest, msg)
        except WebSocketDisconnect:
            pass
        except Exception as e:
            log.warning("UAV websocket lỗi: %s", e)
        finally:
            sender.cancel()
            self.connected = False
            self.service.node_connected = False
            self.bus.publish("link", {"connected": False}, "critical",
                             "MẤT KẾT NỐI với UAV — đang chờ kết nối lại")

    async def _authenticate(self, ws: WebSocket) -> dict | None:
        """Chờ `hello` kèm token đúng trong 5 giây. Trả về hello nếu hợp lệ; ngược lại từ chối + đóng."""
        try:
            raw = await asyncio.wait_for(ws.receive(), timeout=5.0)
            msg = decode_ws_message(raw) if raw.get("type") != "websocket.disconnect" else None
        except (asyncio.TimeoutError, WebSocketDisconnect, RuntimeError):
            msg = None
        if msg and msg.get("type") == "hello" and self.auth.check_node(msg.get("token")):
            msg.pop("token", None)
            return msg
        log.warning("Từ chối UAV: thiếu/sai token")
        try:
            await ws.send_json({"type": "reject", "reason": "Xác thực thất bại (token UAV không hợp lệ)"})
            await ws.close(code=1008)
        except Exception:
            pass
        return None

    def _on_hello(self, msg: dict) -> None:
        node_session = msg.get("session_id")
        active = self.service.active_session_id
        if self.pending_start is not None:
            cmd, self.pending_start = self.pending_start, None
            self.queue.put_nowait(cmd)
        elif active is not None and node_session != active and self.last_start:
            # UAV khởi động lại giữa phiên → gửi lại lệnh bắt đầu phiên hiện tại
            self.queue.put_nowait(self.last_start)
        elif active is None and node_session is not None:
            # UAV còn chạy phiên cũ mà trung tâm không còn → yêu cầu dừng
            self.queue.put_nowait({"type": "stop_session"})
        if active is not None and node_session == active:
            self.bus.publish("link", {"resumed": True}, "success", f"Khôi phục kết nối, tiếp tục phiên #{active}")

    async def _sender(self, ws: WebSocket) -> None:
        while True:
            cmd = await self.queue.get()
            await ws.send_json(cmd)
