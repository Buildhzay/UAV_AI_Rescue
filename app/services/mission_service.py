"""
Mission Service — tạo và theo dõi nhiệm vụ thả vật phẩm cứu hộ (MÔ PHỎNG).

Quy trình (Bước 10 → 11):
  1. Người vận hành xác nhận nạn nhân (status = confirmed).
  2. Chọn vật phẩm → tạo nhiệm vụ (created). Tính quãng đường từ vị trí UAV
     hiện tại tới nạn nhân (ưu tiên tọa độ ĐÃ XÁC MINH, nếu chưa có thì dùng
     tọa độ ƯỚC LƯỢNG và ghi chú rõ).
  3. "Xuất phát" → en_route → tự chuyển dropping → delivered theo thời gian mô phỏng.
  4. Đội cứu hộ xác nhận → completed. Có thể hủy (cancelled) hoặc báo lỗi (failed).

KHÔNG có lệnh điều khiển phần cứng nào được gửi đi.
"""
from __future__ import annotations

import logging
import threading
import time

from app.config import Settings
from app.core.localization import haversine_m
from app.core.rescue_simulator import (PAYLOAD_CATALOG, MissionPlan, MissionStatus, MissionValidationError,
                                       can_transition, validate_payload)
from app.database.repository import Repository
from app.services.events import EventBus

log = logging.getLogger(__name__)


class MissionService:
    def __init__(self, repo: Repository, bus: EventBus, settings: Settings, pose_getter=lambda: None):
        self.repo = repo
        self.bus = bus
        self.settings = settings
        self.pose_getter = pose_getter  # hàm trả về vị trí UAV hiện tại (dict) hoặc None
        self._lock = threading.Lock()
        self._plans: dict[int, MissionPlan] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # --------------------------------------------------------------- tạo
    def create(self, victim_id: int, payload: list[str], note: str | None = None,
               confirm_victim: bool = False, session_id: int | None = None) -> dict:
        victim = self.repo.get_victim(victim_id)
        if victim is None:
            raise MissionValidationError(f"Không tìm thấy nạn nhân #{victim_id}")
        if victim["status"] in ("false_positive", "rescued"):
            raise MissionValidationError(f"Nạn nhân #{victim_id} có trạng thái '{victim['status']}', không thể tạo nhiệm vụ")
        # Kiểm tra payload TRƯỚC khi thay đổi bất kỳ trạng thái nào (tránh tác dụng phụ khi yêu cầu không hợp lệ)
        weight = validate_payload(payload)
        if victim["status"] == "detected":
            if not confirm_victim:
                raise MissionValidationError("Nạn nhân chưa được người vận hành xác nhận (status=confirmed)")
            victim = self.repo.update_victim(victim_id, status="confirmed")

        if victim.get("verified_lat") is not None:
            tlat, tlon, coord_kind = victim["verified_lat"], victim["verified_lon"], "đã xác minh"
        else:
            tlat, tlon, coord_kind = victim["est_lat"], victim["est_lon"], "ước lượng"
        pose = self.pose_getter()
        if pose and tlat is not None:
            distance = haversine_m(pose["lat"], pose["lon"], tlat, tlon)
        else:
            distance = 50.0  # không có vị trí UAV hiện tại → giả định khoảng cách demo
        plan = MissionPlan.from_distance(distance, self.settings.uav_speed_mps, self.settings.mission_time_scale)
        full_note = f"[Tọa độ {coord_kind}] " + (note or "")
        mid = self.repo.create_mission(session_id if session_id is not None else victim["session_id"], victim_id,
                                       payload, weight, tlat, tlon, round(distance, 1),
                                       round(plan.flight_time_s, 1), full_note.strip())
        self._plans[mid] = plan
        mission = self.repo.get_mission(mid)
        names = ", ".join(PAYLOAD_CATALOG[c].name for c in payload)
        self.bus.publish("mission", mission, "info", f"Tạo nhiệm vụ #{mid}: {names} → nạn nhân #{victim_id}")
        return mission

    # ------------------------------------------------------- chuyển trạng thái
    def launch(self, mission_id: int) -> dict:
        return self.set_status(mission_id, MissionStatus.EN_ROUTE.value, "UAV xuất phát tới vị trí nạn nhân (mô phỏng)")

    def set_status(self, mission_id: int, new_status: str, message: str | None = None) -> dict:
        with self._lock:
            m = self.repo.get_mission(mission_id)
            if m is None:
                raise MissionValidationError(f"Không tìm thấy nhiệm vụ #{mission_id}")
            if not can_transition(m["status"], new_status):
                raise MissionValidationError(f"Không thể chuyển từ '{m['status']}' sang '{new_status}'")
            m = self.repo.set_mission_status(mission_id, new_status, message)
            if new_status == MissionStatus.COMPLETED.value:
                # Đội cứu hộ xác nhận đã tiếp cận → cập nhật trạng thái nạn nhân
                v = self.repo.update_victim(m["victim_id"], status="rescued")
                self.bus.publish("victim_update", v)
        level = {"completed": "success", "delivered": "success", "failed": "critical", "cancelled": "warning"}.get(new_status)
        self.bus.publish("mission", m, level or "info", f"Nhiệm vụ #{mission_id}: {new_status}")
        return m

    def _plan_for(self, m: dict) -> MissionPlan:
        plan = self._plans.get(m["id"])
        if plan is None:  # sau khi khởi động lại server: dựng lại từ DB
            plan = MissionPlan(m.get("distance_m") or 50.0, m.get("planned_flight_s") or 10.0,
                               4.0 * self.settings.mission_time_scale)
            self._plans[m["id"]] = plan
        return plan

    def tick(self) -> None:
        """Tự động tiến trình en_route → dropping → delivered theo thời gian mô phỏng."""
        for m in self.repo.list_missions(active_only=True):
            if m["status"] not in ("en_route", "dropping") or not m.get("started_at"):
                continue
            plan = self._plan_for(m)
            target = plan.status_at(time.time() - m["started_at"]).value
            order = ["en_route", "dropping", "delivered"]
            while order.index(m["status"]) < order.index(target):
                nxt = order[order.index(m["status"]) + 1]
                msg = {"dropping": "Đến vị trí — đang thả vật phẩm (mô phỏng)",
                       "delivered": "Đã thả vật phẩm (mô phỏng) — chờ đội cứu hộ xác nhận"}[nxt]
                try:
                    m = self.set_status(m["id"], nxt, msg)
                except MissionValidationError:
                    break

    def with_progress(self, missions: list[dict]) -> list[dict]:
        now = time.time()
        for m in missions:
            if m["status"] in ("en_route", "dropping") and m.get("started_at"):
                m["progress"] = round(self._plan_for(m).progress(now - m["started_at"]), 3)
            elif m["status"] in ("delivered", "completed"):
                m["progress"] = 1.0
            else:
                m["progress"] = 0.0
        return missions

    # ------------------------------------------------------------ luồng nền
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()

        def run():
            while not self._stop.wait(0.5):
                try:
                    self.tick()
                except Exception:
                    log.exception("Lỗi cập nhật trạng thái nhiệm vụ mô phỏng")
        self._thread = threading.Thread(target=run, name="mission-ticker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
