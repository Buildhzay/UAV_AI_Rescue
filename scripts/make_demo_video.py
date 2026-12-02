"""
Tạo VIDEO MÔ PHỎNG UAV bay trinh sát vùng ngập lụt, kèm GROUND TRUTH.

Đầu ra (mặc định trong data/videos/):
  demo_flood_synthetic.mp4      — video nhìn từ trên xuống (camera nadir)
  demo_flood_synthetic.gt.json  — nhãn bbox từng frame + telemetry UAV từng frame
                                  + tọa độ GPS THẬT (mô phỏng) của từng nạn nhân

Mục đích:
  * Chạy thử TOÀN BỘ luồng hệ thống (tracking → định vị → DB → giao diện)
    khi chưa có model AI / UAV thật (dùng detector "simulated").
  * Kiểm tra sai số định vị: so sánh tọa độ ước lượng với tọa độ thật.
  * Kiểm thử độ chính xác của code đánh giá mAP.

LƯU Ý: đây là ảnh đồ họa đơn giản. YOLOv8 pretrained (COCO) thường KHÔNG
nhận ra hình người vẽ tay này — để demo YOLO hãy dùng video drone thật
(xem README, mục "Dữ liệu demo").

Chạy:  python scripts/make_demo_video.py  [--seconds 60] [--fps 15]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings, resolve_path  # noqa: E402
from app.core.localization import CameraModel, UAVPose, VictimLocalizer, offset_latlon  # noqa: E402
from app.services.telemetry_service import SimulatedFlight  # noqa: E402

RES = 0.04  # mét / pixel của bản đồ texture
PERSON_SCALE = 1.3  # phóng to nhẹ hình người để dễ quan sát trên dashboard


def smooth_noise(h: int, w: int, scale: int, rng: np.random.Generator) -> np.ndarray:
    small = rng.random((max(2, h // scale), max(2, w // scale))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


class World:
    """Bản đồ mặt đất (texture) trong hệ tọa độ cục bộ (east, north) mét."""

    def __init__(self, e_min, e_max, n_min, n_max, rng):
        self.e_min, self.e_max, self.n_min, self.n_max = e_min, e_max, n_min, n_max
        w, h = int((e_max - e_min) / RES), int((n_max - n_min) / RES)
        self.w, self.h = w, h
        # Nước lũ màu nâu đục, có gợn
        n1 = smooth_noise(h, w, 200, rng)
        n2 = smooth_noise(h, w, 25, rng)
        base = np.stack([95 + 30 * n1, 115 + 25 * n1, 125 + 20 * n1], axis=-1)  # BGR nâu
        base += (n2[..., None] - 0.5) * 18
        tex = base.clip(0, 255).astype(np.uint8)
        # Đảo đất / bãi cỏ
        land = smooth_noise(h, w, 400, rng) > 0.68
        green = np.stack([60 + 40 * n2, 120 + 40 * n2, 70 + 20 * n2], -1).clip(0, 255).astype(np.uint8)
        tex[land] = green[land]
        self.tex = tex
        self.rng = rng
        self.roofs: list[tuple[float, float, float, float, float]] = []

    def to_px(self, e, n):
        return int((e - self.e_min) / RES), int((self.n_max - n) / RES)

    def add_roof(self, e, n, w_m, h_m, angle, color):
        cx, cy = self.to_px(e, n)
        box = cv2.boxPoints(((cx, cy), (w_m / RES, h_m / RES), angle)).astype(np.int32)
        cv2.fillPoly(self.tex, [box], color)
        # đường nóc mái
        mid = box.mean(axis=0).astype(int)
        cv2.polylines(self.tex, [box], True, tuple(int(c * 0.7) for c in color), 6)
        cv2.line(self.tex, tuple((box[0] + box[1]) // 2), tuple((box[2] + box[3]) // 2),
                 tuple(int(c * 0.8) for c in color), 5)
        self.roofs.append((e, n, w_m, h_m, angle))
        return mid

    def add_tree(self, e, n, r_m):
        cx, cy = self.to_px(e, n)
        cv2.circle(self.tex, (cx, cy), int(r_m / RES), (35, 85, 40), -1)
        cv2.circle(self.tex, (cx - 8, cy - 8), int(r_m / RES * 0.6), (50, 110, 55), -1)

    def add_debris(self, e, n):
        cx, cy = self.to_px(e, n)
        L = int(self.rng.uniform(1.0, 3.0) / RES)
        ang = self.rng.uniform(0, math.pi)
        p2 = (int(cx + L * math.cos(ang)), int(cy + L * math.sin(ang)))
        cv2.line(self.tex, (cx, cy), p2, (60, 75, 90), int(0.25 / RES))


class Person:
    """Nạn nhân nhìn từ trên xuống. kind: standing | lying | waving | in_water."""

    def __init__(self, pid, e, n, kind, heading, shirt, rng):
        self.pid, self.e0, self.n0, self.kind, self.heading = pid, e, n, kind, heading
        self.shirt = shirt
        self.phase = rng.uniform(0, 6.28)
        self.drift = (rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15)) if kind == "in_water" else (0, 0)

    def position(self, t):
        return self.e0 + self.drift[0] * t, self.n0 + self.drift[1] * t

    def shapes(self, t):
        """Các hình (ellipse) trong hệ cục bộ mét: (de, dn, rx, ry, angle_deg, color)."""
        k = PERSON_SCALE
        return [(de * k, dn * k, rx * k, ry * k, a, c) for (de, dn, rx, ry, a, c) in self._shapes(t)]

    def _shapes(self, t):
        skin, hair = (120, 160, 205), (30, 30, 35)
        h = self.heading
        if self.kind == "lying":
            # thân dài 1.7 m nằm theo hướng heading
            ux, uy = math.sin(math.radians(h)), math.cos(math.radians(h))
            return [(0, 0, 0.28, 0.6, h, self.shirt),
                    (ux * 0.75, uy * 0.75, 0.13, 0.13, 0, hair),
                    (-ux * 0.6, -uy * 0.6, 0.22, 0.35, h, (70, 60, 50))]
        shapes = [(0, 0, 0.3, 0.2, h, self.shirt), (0, 0, 0.12, 0.12, 0, hair)]
        if self.kind == "waving":
            a = math.radians(h + 90)
            swing = 0.25 * math.sin(t * 6 + self.phase)
            for side in (1, -1):
                ex = side * (0.42 + 0.05 * swing) * math.cos(a)
                ny = -side * (0.42 + 0.05 * swing) * math.sin(a) + swing * 0.3
                shapes.append((ex, ny, 0.07, 0.07, 0, skin))
        if self.kind == "in_water":
            shapes.insert(0, (0, 0, 0.55, 0.5, 0, (150, 165, 170)))  # vòng nước xao động
        return shapes


def render_person(frame, person, t, pose, cam, loc, base_lat, base_lon):
    """Vẽ người lên frame, trả về bbox pixel (hoặc None nếu ngoài khung)."""
    e, n = person.position(t)
    pts_all = []
    shapes = person.shapes(t)
    projected = []
    for de, dn, rx, ry, ang, color in shapes:
        lat, lon = offset_latlon(base_lat, base_lon, e + de, n + dn)
        c = loc.ground_to_pixel(lat, lon, pose, cam)
        if c is None:
            return None
        # quy đổi bán kính mét → pixel (camera nadir: tỉ lệ đồng đều)
        px_per_m = cam.fx / pose.altitude_m
        rot = ang - pose.heading_deg  # xoay theo hướng camera
        projected.append((c, (max(1, rx * px_per_m), max(1, ry * px_per_m)), rot, color))
        box = cv2.boxPoints((c, (2 * rx * px_per_m, 2 * ry * px_per_m), rot))
        pts_all.append(box)
    for c, axes, rot, color in projected:
        cv2.ellipse(frame, (int(c[0]), int(c[1])), (int(round(axes[0])), int(round(axes[1]))),
                    rot, 0, 360, color, -1, cv2.LINE_AA)
    pts = np.concatenate(pts_all)
    # bbox chỉ tính phần thân người (bỏ vòng nước) — giống cách gán nhãn thật
    body = np.concatenate(pts_all[1:] if person.kind == "in_water" else pts_all)
    x1, y1 = body.min(axis=0)
    x2, y2 = body.max(axis=0)
    H, W = frame.shape[:2]
    full_area = (x2 - x1) * (y2 - y1)
    cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    if (cx2 - cx1) * (cy2 - cy1) < 0.5 * full_area:  # bị cắt quá nửa → không gán nhãn
        return None
    _ = pts
    return [round(float(cx1), 1), round(float(cy1), 1), round(float(cx2), 1), round(float(cy2), 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/videos/demo_flood_synthetic.mp4")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    s = get_settings()
    rng = np.random.default_rng(args.seed)
    alt, speed, hfov = 22.0, 5.0, s.camera_hfov_deg
    flight = SimulatedFlight(s.uav_start_lat, s.uav_start_lon, alt, speed, leg_length_m=110,
                             leg_spacing_m=15, legs=4, gimbal_pitch_deg=-90.0, battery_drain_pct_per_min=3.0)
    world = World(-30, 145, -22, 65, rng)

    # Nhà cửa bị ngập (mái nhà), cây, rác trôi
    roofs = [(15, 3, 9, 7, 10, (70, 70, 160)), (55, -5, 8, 6, -5, (110, 110, 115)),
             (95, 16, 10, 7, 20, (60, 90, 170)), (35, 14, 8, 8, 0, (120, 120, 125)),
             (125, 30, 9, 6, -15, (70, 70, 160)), (72, 31, 7, 6, 5, (90, 100, 110))]
    for r in roofs:
        world.add_roof(*r)
    for _ in range(40):
        world.add_tree(rng.uniform(-25, 140), rng.uniform(-18, 60), rng.uniform(1.2, 2.8))
    for _ in range(120):
        world.add_debris(rng.uniform(-25, 140), rng.uniform(-18, 60))

    shirts = [(40, 40, 220), (0, 200, 255), (230, 120, 20), (40, 200, 60), (200, 60, 200),
              (255, 255, 255), (20, 140, 255), (180, 40, 40), (0, 230, 230)]
    people = [
        Person(1, 15, 3, "waving", 30, shirts[0], rng),        # trên mái nhà
        Person(2, 17, 4.5, "standing", 200, shirts[1], rng),   # cùng mái nhà
        Person(3, 40, -2, "in_water", 0, shirts[2], rng),
        Person(4, 55, -5, "lying", 70, shirts[3], rng),        # nằm trên mái
        Person(5, 82, 7.5, "in_water", 0, shirts[4], rng),     # vùng chồng lấn 2 luống bay → thấy 2 lần
        Person(6, 95, 16, "waving", 120, shirts[5], rng),
        Person(7, 70, 14, "standing", 10, shirts[6], rng),
        Person(8, 35, 14, "waving", 250, shirts[7], rng),
        Person(9, 90, 29, "in_water", 0, shirts[8], rng),
    ]

    cam = CameraModel(args.width, args.height, hfov)
    loc = VictimLocalizer()
    out_path = resolve_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.width, args.height))
    if not writer.isOpened():
        out_path = out_path.with_suffix(".avi")
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"MJPG"), args.fps, (args.width, args.height))
    if not writer.isOpened():
        raise SystemExit("Không tạo được file video (thiếu codec)")

    n_frames = int(args.seconds * args.fps)
    gt = {"meta": {"is_simulated": True, "description": "Video mô phỏng — dữ liệu tổng hợp, KHÔNG phải ảnh thật",
                   "fps": args.fps, "width": args.width, "height": args.height, "altitude_m": alt,
                   "hfov_deg": hfov, "gimbal_pitch_deg": -90.0, "frames": n_frames,
                   "victims": []},
          "frames": {}, "poses": {}}
    for p in people:
        lat, lon = offset_latlon(s.uav_start_lat, s.uav_start_lon, p.e0, p.n0)
        gt["meta"]["victims"].append({"id": p.pid, "kind": p.kind, "lat": lat, "lon": lon,
                                      "drift_mps": list(p.drift)})

    for i in range(n_frames):
        t = i / args.fps
        e_uav, n_uav, hdg = flight.local_pose(t)
        pose_sim = flight.pose_at(i, t)
        pose = UAVPose(pose_sim.lat, pose_sim.lon, alt, hdg, -90.0, 0.0, t, speed, pose_sim.battery_pct, True)

        # Ánh xạ affine frame → texture qua 3 góc ảnh
        src, dst = [], []
        for u, v in [(0, 0), (args.width, 0), (0, args.height)]:
            g = loc.pixel_to_ground(u, v, pose, cam)
            e, n = e_uav + g.east_m, n_uav + g.north_m
            src.append(world.to_px(e, n))
            dst.append((u, v))
        M = cv2.getAffineTransform(np.float32(dst), np.float32(src))
        frame = cv2.warpAffine(world.tex, M, (args.width, args.height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REFLECT)

        labels = []
        for p in people:
            bbox = render_person(frame, p, t, pose, cam, loc, s.uav_start_lat, s.uav_start_lon)
            if bbox:
                labels.append({"id": p.pid, "bbox": bbox, "kind": p.kind})

        # nhiễu cảm biến + dao động độ sáng nhẹ
        noise = rng.normal(0, 4, frame.shape).astype(np.int16)
        gain = 1.0 + 0.04 * math.sin(t * 0.7)
        frame = np.clip(frame.astype(np.int16) * gain + noise, 0, 255).astype(np.uint8)
        writer.write(frame)
        gt["frames"][str(i)] = labels
        gt["poses"][str(i)] = {"lat": pose.lat, "lon": pose.lon, "alt": alt, "heading": round(hdg, 2),
                               "pitch": -90.0, "gimbal_yaw": 0.0, "speed": speed,
                               "battery": round(pose.battery_pct, 2)}
        if i % 150 == 0:
            print(f"  frame {i}/{n_frames}  người trong khung: {len(labels)}")

    writer.release()
    gt_path = out_path.with_suffix(".gt.json")
    gt_path.write_text(json.dumps(gt, ensure_ascii=False), encoding="utf-8")
    labelled = sum(1 for v in gt["frames"].values() if v)
    print(f"✔ Video: {out_path}\n✔ Ground truth: {gt_path}\n  {n_frames} frame, {labelled} frame có người, "
          f"{len(people)} nạn nhân mô phỏng")


if __name__ == "__main__":
    main()
