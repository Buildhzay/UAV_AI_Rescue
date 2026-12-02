"""Module 9 — SQLite: lược đồ, chống trùng, ràng buộc, thống kê."""
import sqlite3

import pytest


def make_session(repo):
    return repo.create_session("test", "video.mp4", "simulated", "m", "sim", 16.0, 107.0)


def test_schema_created_and_idempotent(tmp_path):
    from app.database.database import Database

    path = tmp_path / "x.db"
    Database(path).close()
    db = Database(path)           # mở lại không lỗi, không nhân đôi schema_info
    assert len(db.query("SELECT * FROM schema_info")) == 1
    tables = {r["name"] for r in db.query("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"flight_sessions", "victims", "detections", "missions", "mission_events", "telemetry",
            "performance_stats"} <= tables
    db.close()


def test_upsert_victim_unique_per_session_track(repo):
    sid = make_session(repo)
    v1, new1 = repo.upsert_victim(sid, 5, 0.6, 16.0, 107.0, 3.0, "ground_projection", True)
    v2, new2 = repo.upsert_victim(sid, 5, 0.9, 16.0001, 107.0, 3.0, "ground_projection", True)
    assert (new1, new2) == (True, False) and v1 == v2
    v = repo.get_victim(v1)
    assert v["best_confidence"] == pytest.approx(0.9) and v["detection_count"] == 2
    assert len(repo.list_victims(sid)) == 1                       # không tạo bản ghi trùng


def test_same_track_id_in_different_sessions_are_different_victims(repo):
    a, b = make_session(repo), make_session(repo)
    va, _ = repo.upsert_victim(a, 1, 0.5, 0, 0, 1, "m", True)
    vb, _ = repo.upsert_victim(b, 1, 0.5, 0, 0, 1, "m", True)
    assert va != vb


def test_update_victim_validation(repo):
    sid = make_session(repo)
    vid, _ = repo.upsert_victim(sid, 1, 0.5, 16.0, 107.0, 3.0, "m", True)
    with pytest.raises(ValueError):
        repo.update_victim(vid, status="khong_hop_le")
    with pytest.raises(ValueError):
        repo.update_victim(vid, priority="khan_cap_vo_cuc")
    with pytest.raises(ValueError):
        repo.update_victim(vid, verified_lat=16.0)                # thiếu kinh độ
    with pytest.raises(ValueError):
        repo.update_victim(vid, verified_lat=95.0, verified_lon=107.0)
    v = repo.update_victim(vid, status="confirmed", priority="high", verified_lat=16.1, verified_lon=107.1)
    assert v["status"] == "confirmed" and v["verified_lat"] == 16.1 and v["verified_at"] is not None
    assert v["est_lat"] == 16.0                                   # tọa độ ước lượng KHÔNG bị ghi đè bởi xác minh


def test_check_constraints_reject_bad_status(db, repo):
    sid = make_session(repo)
    vid, _ = repo.upsert_victim(sid, 1, 0.5, 0, 0, 1, "m", True)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE victims SET status='bay_bay' WHERE id=?", (vid,))


def test_foreign_keys_cascade_on_session_delete(db, repo):
    sid = make_session(repo)
    vid, _ = repo.upsert_victim(sid, 1, 0.5, 0, 0, 1, "m", True)
    repo.add_detection(sid, vid, 1, 1.0, 0.5, [0, 0, 1, 1], {"lat": 1, "lon": 1}, None)
    db.execute("DELETE FROM flight_sessions WHERE id=?", (sid,))
    assert db.query("SELECT * FROM victims") == [] and db.query("SELECT * FROM detections") == []


def test_transaction_rolls_back_on_error(db):
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction() as c:
            c.execute("INSERT INTO flight_sessions(name, started_at) VALUES ('a', 1)")
            c.execute("INSERT INTO victims(session_id, track_id, first_seen, last_seen, best_confidence, last_confidence)"
                      " VALUES (999, 1, 1, 1, 1, 1)")             # vi phạm khóa ngoại → toàn bộ rollback
    assert db.query("SELECT * FROM flight_sessions") == []


def test_mission_lifecycle_and_events(repo):
    sid = make_session(repo)
    vid, _ = repo.upsert_victim(sid, 1, 0.5, 16.0, 107.0, 3, "m", True)
    mid = repo.create_mission(sid, vid, ["life_buoy"], 1.2, 16.0, 107.0, 50.0, 10.0, "ghi chú")
    m = repo.get_mission(mid)
    assert m["status"] == "created" and m["payload"] == ["life_buoy"] and len(m["events"]) == 1
    repo.set_mission_status(mid, "en_route", "đi")
    m = repo.set_mission_status(mid, "completed", "xong")
    assert m["started_at"] is not None and m["completed_at"] is not None and len(m["events"]) == 3
    assert repo.list_missions(active_only=True) == []


def test_close_dangling_sessions(repo):
    make_session(repo)
    assert repo.close_dangling_sessions() == 1
    assert repo.list_sessions()[0]["status"] == "aborted"


def test_end_session_only_once(repo):
    sid = make_session(repo)
    repo.end_session(sid, "completed", 10, 15.0, 5.0)
    repo.end_session(sid, "aborted", 99, 1.0, 1.0)               # lần 2 không được ghi đè
    s = repo.get_session(sid)
    assert s["status"] == "completed" and s["frames_processed"] == 10


def test_dashboard_stats(repo):
    sid = make_session(repo)
    for t, st, pr in [(1, "detected", "critical"), (2, "confirmed", "medium"), (3, "false_positive", "medium")]:
        vid, _ = repo.upsert_victim(sid, t, 0.8, 0, 0, 1, "m", True)
        repo.update_victim(vid, status=st, priority=pr)
    s = repo.dashboard_stats(sid)["victims"]
    assert s["total"] == 3 and s["detected"] == 1 and s["confirmed"] == 1 and s["false_positive"] == 1
    assert s["urgent"] == 1 and s["avg_conf"] == pytest.approx(0.8)    # báo nhầm không tính vào độ tin cậy TB


def test_performance_records_keep_null_map_when_not_measured(repo):
    repo.add_performance("benchmark", backend="hog", fps=20.0, latency_mean_ms=50.0)
    rec = repo.list_performance("benchmark")[0]
    assert rec["fps"] == 20.0 and rec["map50"] is None            # không bao giờ điền sẵn mAP
    with pytest.raises(sqlite3.IntegrityError):
        repo.add_performance("khong_hop_le")


def test_nearby_victims_excludes_false_positive(repo):
    sid = make_session(repo)
    vid, _ = repo.upsert_victim(sid, 1, 0.8, 16.0, 107.0, 3, "m", True)
    assert len(repo.find_nearby_victims(sid, 16.0, 107.0, 0.001)) == 1
    repo.update_victim(vid, status="false_positive")
    assert repo.find_nearby_victims(sid, 16.0, 107.0, 0.001) == []
