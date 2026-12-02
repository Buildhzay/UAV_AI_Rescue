"""Module 5 — định vị. LƯU Ý: các test chiếu hình học kiểm tra tính ĐÚNG ĐẮN TOÁN HỌC của phép chiếu,
không chứng minh độ chính xác ngoài đời thực (cần dữ liệu có GPS thật + hiệu chỉnh camera)."""
import json
import math

import numpy as np
import pytest

from app.core.localization import (CameraModel, LocationEstimate, UAVPose, VictimLocalizer, fuse_estimates,
                                   haversine_m, latlon_to_local, offset_latlon)

POSE = UAVPose(16.4637, 107.5909, altitude_m=20.0, heading_deg=0.0, gimbal_pitch_deg=-90.0)
CAM = CameraModel(1000, 500, hfov_deg=90.0)   # fx = 500 px


def test_offset_and_inverse_roundtrip():
    lat, lon = offset_latlon(16.0, 107.0, east_m=123.0, north_m=-45.0)
    e, n = latlon_to_local(16.0, 107.0, lat, lon)
    assert e == pytest.approx(123.0, abs=0.01) and n == pytest.approx(-45.0, abs=0.01)


def test_haversine_one_degree_latitude():
    assert haversine_m(0, 0, 1, 0) == pytest.approx(111_195, rel=1e-3)


def test_nadir_image_center_is_directly_below_uav():
    est = VictimLocalizer().pixel_to_ground(CAM.cx, CAM.cy, POSE, CAM)
    assert est.method == "ground_projection"
    assert haversine_m(est.lat, est.lon, POSE.lat, POSE.lon) < 0.01


def test_nadir_known_geometry_right_edge_is_altitude_meters_east():
    # hfov 90° → mép phải ảnh lệch 1×độ cao về bên phải. Heading Bắc → bên phải = Đông.
    est = VictimLocalizer().pixel_to_ground(CAM.image_width, CAM.cy, POSE, CAM)
    assert est.east_m == pytest.approx(20.0, abs=1e-6) and est.north_m == pytest.approx(0.0, abs=1e-6)


def test_heading_rotates_footprint():
    pose = UAVPose(16.4637, 107.5909, 20.0, heading_deg=90.0)     # bay hướng Đông → bên phải ảnh = Nam
    est = VictimLocalizer().pixel_to_ground(CAM.image_width, CAM.cy, pose, CAM)
    assert est.east_m == pytest.approx(0.0, abs=1e-6) and est.north_m == pytest.approx(-20.0, abs=1e-6)


def test_ground_to_pixel_inverts_pixel_to_ground():
    loc = VictimLocalizer()
    pose = UAVPose(16.4637, 107.5909, 35.0, heading_deg=47.0, gimbal_pitch_deg=-75.0)
    for u, v in [(100, 400), (500, 250), (900, 120)]:
        est = loc.pixel_to_ground(u, v, pose, CAM)
        u2, v2 = loc.ground_to_pixel(est.lat, est.lon, pose, CAM)
        assert (u2, v2) == pytest.approx((u, v), abs=0.05)


def test_ray_above_horizon_returns_none():
    pose = UAVPose(16.0, 107.0, 20.0, gimbal_pitch_deg=0.0)       # camera nằm ngang
    assert VictimLocalizer().pixel_to_ground(CAM.cx, 0, pose, CAM) is None    # nửa trên ảnh nhìn lên trời


def test_zero_altitude_returns_none():
    assert VictimLocalizer().pixel_to_ground(10, 10, UAVPose(16.0, 107.0, 0.0), CAM) is None


def test_without_camera_does_not_pretend_uav_position_is_victim_position():
    est = VictimLocalizer().estimate([0, 0, 10, 10], POSE, None)
    assert est.method == "uav_footprint" and est.uncertainty_m >= 50      # sai số lớn, phương pháp được gắn nhãn


def test_oblique_camera_uses_feet_point_nadir_uses_center():
    loc = VictimLocalizer()
    bbox = [450, 100, 550, 300]
    nadir = loc.estimate(bbox, POSE, CAM)
    cx_est = loc.pixel_to_ground(500, 200, POSE, CAM)
    assert (nadir.lat, nadir.lon) == pytest.approx((cx_est.lat, cx_est.lon))
    oblique_pose = UAVPose(16.4637, 107.5909, 20.0, gimbal_pitch_deg=-45.0)
    feet = loc.pixel_to_ground(500, 300, oblique_pose, CAM)
    est = loc.estimate(bbox, oblique_pose, CAM)
    assert (est.lat, est.lon) == pytest.approx((feet.lat, feet.lon))


def test_uncertainty_grows_with_distance_from_nadir():
    loc = VictimLocalizer()
    near = loc.pixel_to_ground(CAM.cx, CAM.cy, POSE, CAM)
    far = loc.pixel_to_ground(CAM.image_width, CAM.cy, POSE, CAM)
    assert far.uncertainty_m > near.uncertainty_m >= loc.err.gps_error_m


def test_fuse_estimates_reduces_but_floors_uncertainty():
    base = lambda lat: LocationEstimate(lat, 107.0, 3.0, "ground_projection")
    fused = fuse_estimates([base(16.00001), base(16.00003), base(16.00002), base(16.00002)])
    assert fused.lat == pytest.approx(16.00002, abs=1e-7)
    assert 2.0 <= fused.uncertainty_m < 3.0       # giảm nhưng không về 0 (lỗi GPS UAV có tương quan)


def test_fuse_ignores_footprint_estimates_when_better_exist():
    good = LocationEstimate(16.0, 107.0, 3.0, "ground_projection")
    bad = LocationEstimate(17.0, 108.0, 100.0, "uav_footprint")
    assert fuse_estimates([bad, good]).lat == pytest.approx(16.0)


def test_pipeline_localization_is_consistent_with_video_ground_truth(demo_video):
    """Chạy cả pipeline trên video mô phỏng và so với tọa độ GT. Video được sinh bằng chính mô hình chiếu này,
    nên test chỉ chứng minh pipeline (tracker + localizer + telemetry) khớp nhau — không phải độ chính xác thực tế."""
    from app.core.detector import SimulatedDetector
    from app.core.pipeline import RescuePipeline
    from app.core.video_source import VideoSource
    from app.services.telemetry_service import SidecarTelemetry

    gt_path = demo_video.with_suffix(".gt.json")
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    fixed = {v["id"]: (v["lat"], v["lon"]) for v in gt["meta"]["victims"] if v["drift_mps"] == [0, 0]}
    pipe = RescuePipeline(SimulatedDetector(gt_path, miss_rate=0, jitter_px=0), draw=False)
    tel = SidecarTelemetry(gt_path)
    vs = VideoSource(str(demo_video), loop=False, realtime=False)
    vs.open()
    errs = []
    for _ in range(200):
        pkt = vs.read()
        if pkt is None:
            break
        res = pipe.process(pkt.frame, pkt.index, tel.pose_at(pkt.index, pkt.video_time_s))
        for v in res.victims:
            for o in gt["frames"].get(str(pkt.index), []):
                b, g = v.track.bbox, np.array(o["bbox"])
                iw, ih = max(0, min(g[2], b[2]) - max(g[0], b[0])), max(0, min(g[3], b[3]) - max(g[1], b[1]))
                iou = iw * ih / ((g[2] - g[0]) * (g[3] - g[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih)
                if iou > 0.5 and o["id"] in fixed:
                    errs.append(haversine_m(v.location.lat, v.location.lon, *fixed[o["id"]]))
    vs.close()
    assert len(errs) > 50
    assert np.percentile(errs, 95) < 0.5
