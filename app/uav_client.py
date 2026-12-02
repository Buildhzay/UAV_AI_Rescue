"""
UAV Client — chạy UAV Node như một tiến trình ĐỘC LẬP, kết nối tới trung tâm
chỉ huy qua WebSocket (mô phỏng đường truyền UAV ↔ mặt đất).

Xử lý sự cố đường truyền:
  * Tự kết nối lại với thời gian chờ tăng dần (1s, 2s, 4s ... tối đa 15s).
  * Trong lúc mất kết nối, UAV VẪN tiếp tục xử lý AI; kết quả phát hiện được
    lưu đệm (tối đa N thông điệp) và gửi bù khi có kết nối lại. Frame video
    không được đệm (chỉ có giá trị tức thời).
  * Heartbeat (ping) mỗi 5 giây để phát hiện kết nối "chết".

Chạy:  python run.py uav --server ws://127.0.0.1:8000/ws/uav
"""
from __future__ import annotations

import asyncio
import json
import logging
import queue
import time
from collections import deque

from app.config import get_settings
from app.protocol import pack_frame
from app.services.uav_node import UAVNode

log = logging.getLogger("uav_client")


class OutboundBuffer:
    """Hàng đợi gửi đi: thread-safe; ưu tiên giữ thông điệp quan trọng khi mất kết nối."""

    IMPORTANT = {"detections", "session_started", "session_ended", "error"}

    def __init__(self, max_buffer: int = 2000):
        self.q: queue.Queue = queue.Queue()
        self.offline: deque = deque(maxlen=max_buffer)
        self.connected = False
        self.dropped = 0

    def put(self, msg: dict) -> None:
        if self.connected:
            self.q.put(msg)
        elif msg.get("type") in self.IMPORTANT:
            if len(self.offline) == self.offline.maxlen:
                self.dropped += 1
            self.offline.append(msg)
        # frame/status khi offline: bỏ qua (không còn giá trị)

    def flush_offline(self) -> int:
        n = 0
        while self.offline:
            self.q.put(self.offline.popleft())
            n += 1
        return n


async def run_client(server_url: str, node_id: str = "UAV-01") -> None:
    try:
        import websockets
    except ImportError as e:  # pragma: no cover
        raise SystemExit("Cần cài thư viện websockets: pip install websockets") from e

    settings = get_settings()
    buf = OutboundBuffer()
    node = UAVNode(settings, buf.put, node_id=node_id)
    node.start()
    backoff = 1.0
    try:
        while True:
            try:
                log.info("Kết nối tới %s ...", server_url)
                async with websockets.connect(server_url, max_size=16 * 1024 * 1024, ping_interval=None) as ws:
                    backoff = 1.0
                    buf.connected = True
                    hello = {"type": "hello", "node_id": node_id, "session_id": node.session_id}
                    if settings.node_token:
                        hello["token"] = settings.node_token  # xác thực trong thông điệp đầu tiên, không đặt trong URL
                    await ws.send(json.dumps(hello))
                    n = buf.flush_offline()
                    log.info("Đã kết nối. Gửi bù %d thông điệp lưu đệm (bỏ %d do tràn đệm)", n, buf.dropped)
                    await _session(ws, buf, node)
            except (OSError, asyncio.TimeoutError) as e:
                log.warning("Không kết nối được: %s", e)
            except Exception as e:  # websockets.ConnectionClosed và lỗi khác
                log.warning("Mất kết nối: %s", e)
            buf.connected = False
            log.info("Thử kết nối lại sau %.0fs (UAV vẫn tiếp tục xử lý và lưu đệm kết quả)", backoff)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 15.0)
    finally:
        node.shutdown()


async def _session(ws, buf: OutboundBuffer, node: UAVNode) -> None:
    async def sender():
        last_ping = time.monotonic()
        while True:
            try:
                msg = buf.q.get_nowait()
            except queue.Empty:
                if time.monotonic() - last_ping > 5:
                    last_ping = time.monotonic()
                    await ws.send(json.dumps({"type": "ping"}))
                await asyncio.sleep(0.01)
                continue
            if msg.get("type") == "frame" and isinstance(msg.get("jpeg"), (bytes, bytearray)):
                # Frame video: nhị phân thô (không base64/JSON)
                await ws.send(pack_frame(msg.get("session_id"), msg.get("frame_index", 0), msg["jpeg"],
                                         msg.get("ts") or time.time()))
            else:
                await ws.send(json.dumps(msg))

    async def receiver():
        async for raw in ws:
            msg = json.loads(raw)
            t = msg.get("type")
            if t == "reject":
                raise SystemExit(f"Trung tâm từ chối kết nối: {msg.get('reason')}")
            if t != "pong":
                node.handle_command(msg)

    tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for t in done:
            if t.exception():
                raise t.exception()
    finally:
        for t in tasks:
            t.cancel()
