"""
EventBus — kênh sự kiện nội bộ, an toàn đa luồng.

Luồng xử lý video (thread) publish sự kiện; WebSocket manager (asyncio)
subscribe để đẩy tới giao diện. Bộ đệm `recent` giữ các cảnh báo gần nhất để
client mới kết nối (hoặc kết nối lại) vẫn thấy được.
"""
from __future__ import annotations

import itertools
import logging
import threading
import time
from collections import deque
from typing import Callable

Subscriber = Callable[[dict], None]
log = logging.getLogger(__name__)


class EventBus:
    def __init__(self, history: int = 200):
        self._subs: list[Subscriber] = []
        self._lock = threading.Lock()
        self._seq = itertools.count(1)
        self.recent_alerts: deque = deque(maxlen=history)

    def subscribe(self, fn: Subscriber) -> Callable[[], None]:
        with self._lock:
            self._subs.append(fn)

        def unsubscribe():
            with self._lock:
                if fn in self._subs:
                    self._subs.remove(fn)
        return unsubscribe

    def publish(self, event_type: str, data: dict | None = None, alert_level: str | None = None,
                message: str | None = None) -> dict:
        event = {"seq": next(self._seq), "type": event_type, "ts": time.time(), "data": data or {}}
        if alert_level:
            event["alert"] = {"level": alert_level, "message": message or event_type}
            self.recent_alerts.append(event)
        with self._lock:
            subs = list(self._subs)
        for fn in subs:
            try:
                fn(event)
            except Exception:
                log.exception("Subscriber xử lý sự kiện %s bị lỗi", event_type)
        return event
