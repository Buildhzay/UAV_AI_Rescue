"""
Repository — toàn bộ truy vấn CSDL tập trung ở đây (tầng truy cập dữ liệu).
Các service và API chỉ gọi hàm của Repository, không viết SQL trực tiếp.
Mọi tham số đều truyền qua placeholder `?` để chống SQL injection.
"""
from __future__ import annotations

import json
import time

from app.database.database import Database
from app.database.models import PRIORITIES, VICTIM_STATUSES


class Repository:
    def __init__(self, db: Database):
        self.db = db

    # =========================================================== sessions
    def create_session(self, name: str, video_source: str, detector_backend: str, model_name: str,
                       telemetry_source: str, start_lat: float | None, start_lon: float | None,
                       is_simulated: bool = True, notes: str | None = None) -> int:
        return self.db.execute(
            """INSERT INTO flight_sessions(name, started_at, video_source, detector_backend, model_name,
               telemetry_source, start_lat, start_lon, is_simulated, notes)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (name, time.time(), video_source, detector_backend, model_name, telemetry_source,
             start_lat, start_lon, int(is_simulated), notes))

    def end_session(self, session_id: int, status: str = "completed", frames: int = 0,
                    avg_fps: float | None = None, avg_latency_ms: float | None = None) -> None:
        self.db.execute(
            """UPDATE flight_sessions SET ended_at=?, status=?, frames_processed=?, avg_fps=?, avg_latency_ms=?
               WHERE id=? AND ended_at IS NULL""",
            (time.time(), status, frames, avg_fps, avg_latency_ms, session_id))

    def update_session_progress(self, session_id: int, frames: int, avg_fps: float, avg_latency_ms: float) -> None:
        self.db.execute("UPDATE flight_sessions SET frames_processed=?, avg_fps=?, avg_latency_ms=? WHERE id=?",
                        (frames, avg_fps, avg_latency_ms, session_id))

    def close_dangling_sessions(self) -> int:
        """Phiên còn 'active' từ lần chạy trước (server bị tắt đột ngột) → đánh dấu 'aborted'."""
        rows = self.db.query("SELECT id FROM flight_sessions WHERE status='active'")
        for r in rows:
            self.db.execute("UPDATE flight_sessions SET status='aborted', ended_at=COALESCE(ended_at, ?) WHERE id=?",
                            (time.time(), r["id"]))
        return len(rows)

    def get_session(self, session_id: int) -> dict | None:
        return self.db.query_one("SELECT * FROM flight_sessions WHERE id=?", (session_id,))

    def list_sessions(self, limit: int = 50) -> list[dict]:
        return self.db.query(
            """SELECT s.*,
                 (SELECT COUNT(*) FROM victims v WHERE v.session_id=s.id AND v.status!='false_positive') AS victim_count,
                 (SELECT COUNT(*) FROM missions m WHERE m.session_id=s.id) AS mission_count
               FROM flight_sessions s ORDER BY s.started_at DESC LIMIT ?""", (limit,))

    # ============================================================ victims
    def upsert_victim(self, session_id: int, track_id: int, confidence: float, est_lat: float | None,
                      est_lon: float | None, uncertainty_m: float | None, loc_method: str | None,
                      is_simulated_location: bool, ts: float | None = None) -> tuple[int, bool]:
        """Thêm nạn nhân mới hoặc cập nhật nạn nhân đã có. Trả về (victim_id, is_new)."""
        ts = ts or time.time()
        with self.db.transaction() as c:
            row = c.execute("SELECT id FROM victims WHERE session_id=? AND track_id=?",
                            (session_id, track_id)).fetchone()
            if row:
                c.execute(
                    """UPDATE victims SET last_seen=?, detection_count=detection_count+1,
                       best_confidence=MAX(best_confidence, ?), last_confidence=?,
                       est_lat=COALESCE(?, est_lat), est_lon=COALESCE(?, est_lon),
                       est_uncertainty_m=COALESCE(?, est_uncertainty_m), loc_method=COALESCE(?, loc_method)
                       WHERE id=?""",
                    (ts, confidence, confidence, est_lat, est_lon, uncertainty_m, loc_method, row["id"]))
                return row["id"], False
            cur = c.execute(
                """INSERT INTO victims(session_id, track_id, first_seen, last_seen, best_confidence, last_confidence,
                   est_lat, est_lon, est_uncertainty_m, loc_method, is_simulated_location)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (session_id, track_id, ts, ts, confidence, confidence, est_lat, est_lon, uncertainty_m,
                 loc_method, int(is_simulated_location)))
            return cur.lastrowid, True

    def record_sighting(self, victim_id: int, confidence: float, est_lat: float | None, est_lon: float | None,
                        uncertainty_m: float | None, loc_method: str | None, ts: float | None = None,
                        count_increment: int = 1) -> None:
        """Cập nhật nạn nhân đã có khi lại thấy họ (theo victim_id, kể cả khi track_id đổi)."""
        self.db.execute(
            """UPDATE victims SET last_seen=?, detection_count=detection_count+?,
               best_confidence=MAX(best_confidence, ?), last_confidence=?,
               est_lat=COALESCE(?, est_lat), est_lon=COALESCE(?, est_lon),
               est_uncertainty_m=COALESCE(?, est_uncertainty_m), loc_method=COALESCE(?, loc_method)
               WHERE id=?""",
            (ts or time.time(), count_increment, confidence, confidence, est_lat, est_lon, uncertainty_m,
             loc_method, victim_id))

    def update_session_meta(self, session_id: int, **fields) -> None:
        allowed = {"detector_backend", "model_name", "telemetry_source", "is_simulated", "notes", "start_lat", "start_lon"}
        data = {k: v for k, v in fields.items() if k in allowed}
        if data:
            sets = ", ".join(f"{k}=?" for k in data)
            self.db.execute(f"UPDATE flight_sessions SET {sets} WHERE id=?", [*data.values(), session_id])

    def get_victim(self, victim_id: int) -> dict | None:
        return self.db.query_one("SELECT * FROM victims WHERE id=?", (victim_id,))

    def list_victims(self, session_id: int | None = None, status: str | None = None,
                     include_false_positive: bool = True, limit: int = 500) -> list[dict]:
        sql = "SELECT * FROM victims WHERE 1=1"
        params: list = []
        if session_id is not None:
            sql += " AND session_id=?"; params.append(session_id)
        if status:
            sql += " AND status=?"; params.append(status)
        if not include_false_positive:
            sql += " AND status!='false_positive'"
        sql += """ ORDER BY CASE priority WHEN 'critical' THEN 0 WHEN 'high' THEN 1
                   WHEN 'medium' THEN 2 ELSE 3 END, first_seen DESC LIMIT ?"""
        params.append(limit)
        return self.db.query(sql, params)

    def find_nearby_victims(self, session_id: int, lat: float, lon: float, radius_deg: float) -> list[dict]:
        """Lọc thô theo hộp bao lat/lon (sau đó service tính khoảng cách chính xác)."""
        return self.db.query(
            """SELECT * FROM victims WHERE session_id=? AND est_lat BETWEEN ? AND ? AND est_lon BETWEEN ? AND ?
               AND status!='false_positive'""",
            (session_id, lat - radius_deg, lat + radius_deg, lon - radius_deg, lon + radius_deg))

    def update_victim(self, victim_id: int, *, status: str | None = None, priority: str | None = None,
                      verified_lat: float | None = None, verified_lon: float | None = None,
                      notes: str | None = None, snapshot_path: str | None = None) -> dict | None:
        if status is not None and status not in VICTIM_STATUSES:
            raise ValueError(f"Trạng thái không hợp lệ: {status}")
        if priority is not None and priority not in PRIORITIES:
            raise ValueError(f"Mức ưu tiên không hợp lệ: {priority}")
        if (verified_lat is None) != (verified_lon is None):
            raise ValueError("Phải cung cấp đủ cả verified_lat và verified_lon")
        if verified_lat is not None and not (-90 <= verified_lat <= 90 and -180 <= verified_lon <= 180):
            raise ValueError("Tọa độ xác minh không hợp lệ")
        sets, params = [], []
        for col, val in (("status", status), ("priority", priority), ("notes", notes),
                         ("snapshot_path", snapshot_path)):
            if val is not None:
                sets.append(f"{col}=?"); params.append(val)
        if verified_lat is not None:
            sets += ["verified_lat=?", "verified_lon=?", "verified_at=?"]
            params += [verified_lat, verified_lon, time.time()]
        if sets:
            params.append(victim_id)
            self.db.execute(f"UPDATE victims SET {', '.join(sets)} WHERE id=?", params)
        return self.get_victim(victim_id)

    # ========================================================= detections
    def add_detection(self, session_id: int, victim_id: int, frame_index: int, ts: float, confidence: float,
                      bbox: list[float], uav: dict, est: dict | None) -> int:
        return self.db.execute(
            """INSERT INTO detections(session_id, victim_id, frame_index, timestamp, confidence, x1, y1, x2, y2,
               uav_lat, uav_lon, uav_alt, uav_heading, est_lat, est_lon, est_uncertainty_m)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (session_id, victim_id, frame_index, ts, confidence, *bbox[:4],
             uav.get("lat"), uav.get("lon"), uav.get("altitude_m"), uav.get("heading_deg"),
             est.get("lat") if est else None, est.get("lon") if est else None,
             est.get("uncertainty_m") if est else None))

    def list_detections(self, victim_id: int | None = None, session_id: int | None = None,
                        limit: int = 200) -> list[dict]:
        sql, params = "SELECT * FROM detections WHERE 1=1", []
        if victim_id is not None:
            sql += " AND victim_id=?"; params.append(victim_id)
        if session_id is not None:
            sql += " AND session_id=?"; params.append(session_id)
        sql += " ORDER BY timestamp DESC LIMIT ?"; params.append(limit)
        return self.db.query(sql, params)

    # =========================================================== missions
    def create_mission(self, session_id: int | None, victim_id: int, payload: list[str], payload_kg: float,
                       target_lat: float | None, target_lon: float | None, distance_m: float | None,
                       planned_flight_s: float | None, note: str | None = None) -> int:
        now = time.time()
        with self.db.transaction() as c:
            mid = c.execute(
                """INSERT INTO missions(session_id, victim_id, payload, payload_kg, status, target_lat, target_lon,
                   distance_m, planned_flight_s, created_at, updated_at, operator_note)
                   VALUES (?,?,?,?, 'created', ?,?,?,?,?,?,?)""",
                (session_id, victim_id, json.dumps(payload), payload_kg, target_lat, target_lon, distance_m,
                 planned_flight_s, now, now, note)).lastrowid
            c.execute("INSERT INTO mission_events(mission_id, timestamp, status, message) VALUES (?,?,?,?)",
                      (mid, now, "created", "Tạo nhiệm vụ (mô phỏng)"))
        return mid

    def set_mission_status(self, mission_id: int, status: str, message: str | None = None) -> dict | None:
        now = time.time()
        with self.db.transaction() as c:
            extra = ""
            if status == "en_route":
                extra = ", started_at=COALESCE(started_at, :now)"
            if status in ("completed", "cancelled", "failed"):
                extra = ", completed_at=:now"
            c.execute(f"UPDATE missions SET status=:status, updated_at=:now{extra} WHERE id=:id",
                      {"status": status, "now": now, "id": mission_id})
            c.execute("INSERT INTO mission_events(mission_id, timestamp, status, message) VALUES (?,?,?,?)",
                      (mission_id, now, status, message))
        return self.get_mission(mission_id)

    def get_mission(self, mission_id: int) -> dict | None:
        m = self.db.query_one(
            """SELECT m.*, v.track_id, v.priority AS victim_priority FROM missions m
               JOIN victims v ON v.id = m.victim_id WHERE m.id=?""", (mission_id,))
        if m:
            m["payload"] = json.loads(m["payload"])
            m["events"] = self.db.query("SELECT * FROM mission_events WHERE mission_id=? ORDER BY timestamp, id",
                                        (mission_id,))
        return m

    def list_missions(self, session_id: int | None = None, active_only: bool = False, limit: int = 200) -> list[dict]:
        sql = """SELECT m.*, v.track_id, v.priority AS victim_priority FROM missions m
                 JOIN victims v ON v.id = m.victim_id WHERE 1=1"""
        params: list = []
        if session_id is not None:
            sql += " AND m.session_id=?"; params.append(session_id)
        if active_only:
            sql += " AND m.status IN ('created','en_route','dropping','delivered')"
        sql += " ORDER BY m.created_at DESC LIMIT ?"; params.append(limit)
        rows = self.db.query(sql, params)
        for r in rows:
            r["payload"] = json.loads(r["payload"])
        return rows

    # ========================================================== telemetry
    def add_telemetry(self, session_id: int, pose: dict, link_quality: float) -> int:
        return self.db.execute(
            """INSERT INTO telemetry(session_id, timestamp, lat, lon, alt, heading, speed, battery, link_quality,
               is_simulated) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (session_id, time.time(), pose["lat"], pose["lon"], pose["altitude_m"], pose["heading_deg"],
             pose.get("speed_mps"), pose.get("battery_pct"), link_quality, int(pose.get("is_simulated", True))))

    def list_telemetry(self, session_id: int, limit: int = 2000) -> list[dict]:
        rows = self.db.query("SELECT * FROM telemetry WHERE session_id=? ORDER BY timestamp DESC LIMIT ?",
                             (session_id, limit))
        return rows[::-1]

    # ======================================================== performance
    def add_performance(self, kind: str, **fields) -> int:
        allowed = {"session_id", "backend", "model_name", "device", "imgsz", "frames", "fps", "latency_mean_ms",
                   "latency_p95_ms", "preprocess_ms", "inference_ms", "tracking_ms", "model_size_mb", "map50",
                   "map50_95", "precision", "recall", "dataset", "notes", "extra_json"}
        data = {k: v for k, v in fields.items() if k in allowed}
        if isinstance(data.get("extra_json"), (dict, list)):
            data["extra_json"] = json.dumps(data["extra_json"], ensure_ascii=False)
        cols = ["kind", "created_at", *data.keys()]
        vals = [kind, time.time(), *data.values()]
        return self.db.execute(f"INSERT INTO performance_stats({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                               vals)

    def list_performance(self, kind: str | None = None, limit: int = 200) -> list[dict]:
        sql, params = "SELECT * FROM performance_stats", []
        if kind:
            sql += " WHERE kind=?"; params.append(kind)
        sql += " ORDER BY created_at DESC LIMIT ?"; params.append(limit)
        return self.db.query(sql, params)

    # ============================================================== stats
    def dashboard_stats(self, session_id: int | None = None) -> dict:
        where, params = ("WHERE session_id=?", (session_id,)) if session_id else ("", ())
        v = self.db.query_one(
            f"""SELECT COUNT(*) AS total,
                  SUM(status='detected') AS detected, SUM(status='confirmed') AS confirmed,
                  SUM(status='rescued') AS rescued, SUM(status='false_positive') AS false_positive,
                  SUM(priority IN ('high','critical') AND status IN ('detected','confirmed')) AS urgent,
                  AVG(CASE WHEN status!='false_positive' THEN best_confidence END) AS avg_conf
                FROM victims {where}""", params) or {}
        m = self.db.query_one(
            f"""SELECT COUNT(*) AS total,
                  SUM(status IN ('created','en_route','dropping','delivered')) AS active,
                  SUM(status='completed') AS completed, SUM(status IN ('failed','cancelled')) AS closed
                FROM missions {where}""", params) or {}
        s = self.db.query_one("SELECT COUNT(*) AS total FROM flight_sessions") or {}
        return {"victims": {k: (v.get(k) or 0) for k in v}, "missions": {k: (m.get(k) or 0) for k in m},
                "sessions_total": s.get("total", 0)}
