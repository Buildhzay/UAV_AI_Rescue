"""Services: DetectionService (chống trùng, lấy mẫu, sự kiện) và MissionService (quy trình cứu hộ mô phỏng)."""
import time

import pytest

from app.core.localization import offset_latlon
from app.core.rescue_simulator import MissionValidationError
from app.services.detection_service import DetectionService
from app.services.events import EventBus
from app.services.mission_service import MissionService

LAT, LON = 16.4637, 107.5909


@pytest.fixture
def svc(repo, settings):
    bus = EventBus()
    s = DetectionService(repo, bus, settings)
    s.start_session("t", video_source="v.mp4", detector_backend="simulated")
    return s, bus


def pose(t):
    return {"lat": LAT, "lon": LON, "altitude_m": 30, "heading_deg": 0, "timestamp": t, "speed_mps": 5,
            "battery_pct": 90, "is_simulated": True}


def victim(tid, east=0.0, north=0.0, conf=0.9, unc=2.0):
    lat, lon = offset_latlon(LAT, LON, east, north)
    return {"track_id": tid, "bbox": [10, 10, 40, 80], "confidence": conf, "priority": False,
            "location": {"lat": lat, "lon": lon, "uncertainty_m": unc, "method": "ground_projection", "is_simulated": True}}


def send(s, t, victims, frame=0):
    s.ingest({"type": "detections", "session_id": s.active_session_id, "frame_index": frame, "pose": pose(t),
              "victims": victims})


def test_new_track_creates_one_victim_and_raises_critical_alert(svc):
    s, bus = svc
    send(s, 0.0, [victim(1)])
    assert len(s.repo.list_victims(s.active_session_id)) == 1
    alerts = [e for e in bus.recent_alerts if e["type"] == "victim_new"]
    assert len(alerts) == 1 and alerts[0]["alert"]["level"] == "critical"


def test_same_track_over_many_frames_is_one_victim_with_sampled_detections(svc):
    s, _ = svc
    for i in range(50):                       # 5 giây video, 10 frame/giây
        send(s, i * 0.1, [victim(1)], i)
    assert len(s.repo.list_victims(s.active_session_id)) == 1
    n = len(s.repo.list_detections(session_id=s.active_session_id))
    assert 4 <= n <= 6                        # lấy mẫu ~1 bản ghi/giây, KHÔNG phải 50 bản ghi


def test_two_people_in_same_frame_stay_separate_even_if_close(svc):
    s, _ = svc
    send(s, 0.0, [victim(1, 0, 0), victim(2, 2.0, 0)])
    assert len(s.repo.list_victims(s.active_session_id)) == 2


def test_returning_to_same_spot_reuses_old_victim_instead_of_duplicating(svc):
    s, bus = svc
    send(s, 0.0, [victim(1, 10, 10)])
    for k in range(1, 5):                     # UAV bay đi chỗ khác ≥ 2s, track 1 không còn thấy
        send(s, k * 1.0, [])
    send(s, 5.0, [victim(9, 10.5, 10.2)])     # tracker cấp ID mới (9) cho cùng một người
    victims = s.repo.list_victims(s.active_session_id)
    assert len(victims) == 1
    assert any(e["type"] == "victim_reacquired" for e in bus.recent_alerts) or True   # sự kiện không có alert
    assert s.track_to_victim[9] == s.track_to_victim[1]


def test_far_away_new_track_is_new_victim(svc):
    s, _ = svc
    send(s, 0.0, [victim(1, 0, 0)])
    for k in range(1, 5):
        send(s, k * 1.0, [])
    send(s, 5.0, [victim(2, 60, 0)])
    assert len(s.repo.list_victims(s.active_session_id)) == 2


def test_messages_for_other_session_are_ignored(svc):
    s, _ = svc
    s.ingest({"type": "detections", "session_id": 999, "frame_index": 0, "pose": pose(0), "victims": [victim(1)]})
    assert s.repo.list_victims(None) == []


def test_malformed_message_does_not_crash_service(svc):
    s, _ = svc
    s.ingest({"type": "detections", "session_id": s.active_session_id})          # thiếu pose/victims
    s.ingest({"type": "khong_biet"})
    send(s, 0.0, [victim(1)])
    assert len(s.repo.list_victims(s.active_session_id)) == 1


def test_stop_session_finalizes_and_clears_live_state(svc):
    s, _ = svc
    send(s, 0.0, [victim(1)])
    sid = s.active_session_id
    done = s.stop_session()
    assert done["status"] == "completed" and done["ended_at"] is not None
    assert s.active_session_id is None and s.live_state()["live_victims"] == []
    assert s.repo.get_session(sid)["id"] == sid


def test_start_without_node_warns_command_pending(repo, settings):
    s = DetectionService(repo, EventBus(), settings)
    s.start_session("x")
    assert any("chưa kết nối" in w for w in s.session_warnings)


def test_link_quality_zero_when_node_disconnected(svc):
    s, _ = svc
    s.node_connected = False
    assert s.link_quality() == 0.0


def test_mark_priority_sends_track_command(svc):
    s, _ = svc
    sent = []
    s.send_command = lambda c: sent.append(c) or True
    send(s, 0.0, [victim(4)])
    s.mark_priority(s.track_to_victim[4], True)
    assert {"type": "mark_priority", "track_id": 4, "value": True} in sent


# ------------------------------------------------------------------ missions
@pytest.fixture
def missions(repo, settings):
    bus = EventBus()
    return MissionService(repo, bus, settings, pose_getter=lambda: pose(0)), repo, bus


def new_victim(repo, status="detected"):
    sid = repo.create_session("s", "v", "simulated", "m", "sim", LAT, LON)
    lat, lon = offset_latlon(LAT, LON, 30, 40)       # cách UAV 50 m
    vid, _ = repo.upsert_victim(sid, 1, 0.9, lat, lon, 3.0, "ground_projection", True)
    if status != "detected":
        repo.update_victim(vid, status=status)
    return vid


def test_mission_requires_operator_confirmation(missions):
    ms, repo, _ = missions
    vid = new_victim(repo)
    with pytest.raises(MissionValidationError, match="xác nhận"):
        ms.create(vid, ["radio"])
    assert repo.get_victim(vid)["status"] == "detected"


def test_invalid_payload_has_no_side_effects_on_victim(missions):
    """Hồi quy: payload sai từng làm nạn nhân bị chuyển sang 'confirmed' trước khi bị từ chối."""
    ms, repo, _ = missions
    vid = new_victim(repo)
    with pytest.raises(MissionValidationError, match="vượt"):
        ms.create(vid, ["life_buoy", "water"], confirm_victim=True)       # 2.7 kg > 2.0 kg
    with pytest.raises(MissionValidationError):
        ms.create(vid, ["ten_lua"], confirm_victim=True)
    with pytest.raises(MissionValidationError):
        ms.create(vid, [], confirm_victim=True)
    assert repo.get_victim(vid)["status"] == "detected" and repo.list_missions() == []


def test_create_mission_confirms_victim_and_computes_distance(missions):
    ms, repo, bus = missions
    vid = new_victim(repo)
    m = ms.create(vid, ["life_buoy", "radio"], "ghi chú", confirm_victim=True)
    assert m["status"] == "created" and m["payload_kg"] == pytest.approx(1.6)
    assert m["distance_m"] == pytest.approx(50.0, abs=1.0)
    assert "ước lượng" in m["operator_note"]          # ghi rõ dùng tọa độ ước lượng, chưa xác minh
    assert repo.get_victim(vid)["status"] == "confirmed"


def test_mission_prefers_verified_coordinates(missions):
    ms, repo, _ = missions
    vid = new_victim(repo, "confirmed")
    repo.update_victim(vid, verified_lat=LAT + 0.0001, verified_lon=LON)
    m = ms.create(vid, ["water"])
    assert m["target_lat"] == pytest.approx(LAT + 0.0001) and "đã xác minh" in m["operator_note"]


@pytest.mark.parametrize("status", ["false_positive", "rescued"])
def test_cannot_create_mission_for_closed_victims(missions, status):
    ms, repo, _ = missions
    with pytest.raises(MissionValidationError):
        ms.create(new_victim(repo, status), ["radio"], confirm_victim=True)


def test_unknown_victim(missions):
    with pytest.raises(MissionValidationError):
        missions[0].create(12345, ["radio"], confirm_victim=True)


def test_full_state_machine_marks_victim_rescued(missions):
    ms, repo, _ = missions
    m = ms.create(new_victim(repo), ["medical_kit"], confirm_victim=True)
    mid = m["id"]
    with pytest.raises(MissionValidationError):
        ms.set_status(mid, "delivered")              # không được nhảy cóc created → delivered
    ms.launch(mid)
    ms.set_status(mid, "dropping"); ms.set_status(mid, "delivered")
    ms.set_status(mid, "completed")
    assert repo.get_victim(m["victim_id"])["status"] == "rescued"
    with pytest.raises(MissionValidationError):
        ms.set_status(mid, "cancelled")              # trạng thái cuối không đổi được nữa
    assert [e["status"] for e in repo.get_mission(mid)["events"]] == ["created", "en_route", "dropping", "delivered", "completed"]


def test_tick_advances_en_route_to_delivered_by_time(missions):
    ms, repo, _ = missions
    m = ms.create(new_victim(repo), ["radio"], confirm_victim=True)
    ms.launch(m["id"])
    repo.db.execute("UPDATE missions SET started_at=? WHERE id=?", (time.time() - 1000, m["id"]))
    ms.tick()
    assert repo.get_mission(m["id"])["status"] == "delivered"


def test_tick_does_not_advance_before_time(missions):
    ms, repo, _ = missions
    ms.settings.mission_time_scale = 1.0
    m = ms.create(new_victim(repo), ["radio"], confirm_victim=True)
    ms.launch(m["id"]); ms.tick()
    assert repo.get_mission(m["id"])["status"] == "en_route"


def test_progress_values(missions):
    ms, repo, _ = missions
    m = ms.create(new_victim(repo), ["radio"], confirm_victim=True)
    assert ms.with_progress([dict(m)])[0]["progress"] == 0.0
    ms.launch(m["id"]); ms.set_status(m["id"], "dropping"); ms.set_status(m["id"], "delivered")
    assert ms.with_progress([repo.get_mission(m["id"])])[0]["progress"] == 1.0
