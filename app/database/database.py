"""
Kết nối SQLite dùng chung, an toàn đa luồng (pipeline chạy ở luồng nền,
API chạy ở event loop). Dùng một kết nối + khóa (lock) — đơn giản, đủ cho demo.
"""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

from app.database.models import SCHEMA_SQL, SCHEMA_VERSION


class Database:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=10)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.executescript(SCHEMA_SQL)
            cur = self._conn.execute("SELECT version FROM schema_info LIMIT 1")
            if cur.fetchone() is None:
                self._conn.execute("INSERT INTO schema_info(version) VALUES (?)", (SCHEMA_VERSION,))
            self._conn.commit()

    @contextmanager
    def transaction(self):
        """Khối giao dịch: tự commit nếu thành công, rollback nếu lỗi."""
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def query(self, sql: str, params: tuple | list = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def query_one(self, sql: str, params: tuple | list = ()) -> dict | None:
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
            return dict(row) if row else None

    def execute(self, sql: str, params: tuple | list = ()) -> int:
        """Chạy câu lệnh ghi, trả về lastrowid."""
        with self.transaction() as c:
            return c.execute(sql, params).lastrowid

    def close(self) -> None:
        with self._lock:
            self._conn.close()
