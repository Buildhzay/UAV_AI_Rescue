"""Module 4 — tracking kiểu ByteTrack."""
import numpy as np

from app.core.detector import Detection
from app.core.tracker import ByteTracker, TrackState, iou_matrix


def det(x, y, w=30, h=60, conf=0.9):
    return Detection(x, y, x + w, y + h, conf)


def run(tracker, frames):
    out = []
    for i, dets in enumerate(frames):
        out.append(tracker.update(dets, i))
    return out


def test_iou_matrix_basic():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], np.float32)
    iou = iou_matrix(a, b)[0]
    assert iou[0] == np.float32(1.0) or abs(iou[0] - 1) < 1e-6
    assert abs(iou[1] - 1 / 3) < 1e-6 and iou[2] == 0


def test_id_persists_for_moving_person_and_confirms_after_min_hits():
    t = ByteTracker(min_hits=3)
    res = run(t, [[det(100 + 4 * i, 100)] for i in range(10)])
    assert res[0] == [] and res[1] == []             # chưa đủ 3 lần → chưa xác nhận (chống báo động giả)
    ids = {tr.track_id for r in res[2:] for tr in r}
    assert ids == {1} and t.total_created == 1


def test_just_confirmed_fires_exactly_once():
    t = ByteTracker(min_hits=3)
    fired = 0
    for i in range(8):   # đọc cờ ngay sau mỗi update (Track là đối tượng dùng chung, cờ bị reset ở frame sau)
        fired += sum(tr.just_confirmed for tr in t.update([det(50, 50)], i))
    assert fired == 1


def test_two_people_get_distinct_stable_ids():
    t = ByteTracker(min_hits=2)
    res = run(t, [[det(50 + i, 50), det(400 - i, 300)] for i in range(12)])
    assert {tr.track_id for tr in res[-1]} == {1, 2} and t.total_created == 2


def test_survives_short_occlusion_keeps_same_id():
    t = ByteTracker(min_hits=2, max_lost=30)
    frames = [[det(100 + 3 * i, 100)] for i in range(6)] + [[] for _ in range(5)] + [[det(100 + 3 * 11, 100)] for _ in range(3)]
    res = run(t, frames)
    assert t.total_created == 1 and [tr.track_id for tr in res[-1]] == [1]


def test_low_confidence_detection_keeps_existing_track():       # ý tưởng cốt lõi của ByteTrack
    t = ByteTracker(high_thresh=0.45, low_thresh=0.15, min_hits=2)
    frames = [[det(100, 100, conf=0.9)] for _ in range(4)] + [[det(101, 100, conf=0.25)] for _ in range(3)]
    res = run(t, frames)
    assert t.total_created == 1 and len(res[-1]) == 1


def test_low_confidence_alone_never_creates_track():
    t = ByteTracker(high_thresh=0.45, low_thresh=0.15)
    run(t, [[det(100, 100, conf=0.3)] for _ in range(6)])
    assert t.total_created == 0


def test_lost_track_removed_after_max_lost():
    t = ByteTracker(min_hits=2, max_lost=5)
    run(t, [[det(100, 100)] for _ in range(4)] + [[] for _ in range(12)])
    assert t.tracks == []


def test_flicker_noise_does_not_become_confirmed():
    t = ByteTracker(min_hits=3)
    res = run(t, [[det(10, 10)], [], [], [det(300, 300)], [], []])
    assert all(r == [] for r in res)


def test_priority_flag_is_applied_and_survives_updates():
    t = ByteTracker(min_hits=2)
    run(t, [[det(100, 100)] for _ in range(3)])
    t.mark_priority(1, True)
    res = t.update([det(101, 100)], 3)
    assert res[0].priority is True
    t.mark_priority(1, False)
    assert t.tracks[0].priority is False


def test_track_to_dict_has_expected_keys():
    t = ByteTracker(min_hits=1)
    tr = t.update([det(1, 1)], 0)[0]
    assert tr.state == TrackState.CONFIRMED
    assert {"track_id", "bbox", "confidence", "state", "priority"} <= set(tr.to_dict())
