"""
Module 8 — Emergency Payload Simulation.

MÔ PHỎNG BẰNG PHẦN MỀM việc thả vật phẩm cứu hộ. Module này KHÔNG gửi lệnh
điều khiển tới bất kỳ phần cứng / cơ cấu thả nào. Việc điều khiển thả tải trọng
vật lý cần thiết bị, quy trình an toàn, giấy phép bay và kiểm thử riêng.

Vòng đời nhiệm vụ (state machine):

    created ──► en_route ──► dropping ──► delivered ──► (completed)
       │            │            │
       └────────────┴────────────┴──► cancelled / failed

Thời gian bay mô phỏng = khoảng cách UAV → nạn nhân / tốc độ bay.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class MissionStatus(str, Enum):
    CREATED = "created"
    EN_ROUTE = "en_route"
    DROPPING = "dropping"
    DELIVERED = "delivered"
    COMPLETED = "completed"   # đội cứu hộ xác nhận đã tiếp cận nạn nhân
    CANCELLED = "cancelled"
    FAILED = "failed"


TERMINAL = {MissionStatus.COMPLETED, MissionStatus.CANCELLED, MissionStatus.FAILED}

# Chuyển trạng thái hợp lệ (dùng để kiểm tra yêu cầu cập nhật thủ công)
ALLOWED_TRANSITIONS: dict[MissionStatus, set[MissionStatus]] = {
    MissionStatus.CREATED: {MissionStatus.EN_ROUTE, MissionStatus.CANCELLED},
    MissionStatus.EN_ROUTE: {MissionStatus.DROPPING, MissionStatus.CANCELLED, MissionStatus.FAILED},
    MissionStatus.DROPPING: {MissionStatus.DELIVERED, MissionStatus.FAILED},
    MissionStatus.DELIVERED: {MissionStatus.COMPLETED, MissionStatus.FAILED},
    MissionStatus.COMPLETED: set(),
    MissionStatus.CANCELLED: set(),
    MissionStatus.FAILED: set(),
}


@dataclass(frozen=True)
class PayloadItem:
    code: str
    name: str
    weight_kg: float
    description: str
    icon: str


PAYLOAD_CATALOG: dict[str, PayloadItem] = {
    "life_buoy": PayloadItem("life_buoy", "Phao cứu sinh", 1.2, "Phao tròn tự bung, dùng cho nạn nhân dưới nước", "🛟"),
    "medical_kit": PayloadItem("medical_kit", "Túi thuốc sơ cứu", 0.8, "Băng gạc, thuốc sát trùng, thuốc hạ sốt", "🩹"),
    "radio": PayloadItem("radio", "Bộ đàm", 0.4, "Bộ đàm cầm tay đã cài kênh cứu hộ", "📻"),
    "water": PayloadItem("water", "Nước uống", 1.5, "3 chai nước 500ml + viên lọc nước", "💧"),
}

MAX_PAYLOAD_KG = 2.0  # tải trọng tối đa giả định của UAV demo


class MissionValidationError(ValueError):
    pass


def validate_payload(codes: list[str]) -> float:
    """Kiểm tra danh sách vật phẩm, trả về tổng khối lượng."""
    if not codes:
        raise MissionValidationError("Phải chọn ít nhất một vật phẩm")
    unknown = [c for c in codes if c not in PAYLOAD_CATALOG]
    if unknown:
        raise MissionValidationError(f"Vật phẩm không hợp lệ: {', '.join(unknown)}")
    total = sum(PAYLOAD_CATALOG[c].weight_kg for c in codes)
    if total > MAX_PAYLOAD_KG:
        raise MissionValidationError(f"Tổng khối lượng {total:.1f} kg vượt tải trọng tối đa {MAX_PAYLOAD_KG} kg")
    return total


def can_transition(current: str, new: str) -> bool:
    try:
        return MissionStatus(new) in ALLOWED_TRANSITIONS[MissionStatus(current)]
    except ValueError:
        return False


@dataclass
class MissionPlan:
    """Kế hoạch bay mô phỏng cho một nhiệm vụ."""
    distance_m: float
    flight_time_s: float
    drop_time_s: float = 4.0

    @classmethod
    def from_distance(cls, distance_m: float, speed_mps: float, time_scale: float = 1.0) -> "MissionPlan":
        speed = max(speed_mps, 0.5)
        # time_scale < 1 giúp demo nhanh hơn thời gian thực (vd 0.2 = nhanh gấp 5 lần)
        return cls(distance_m, max(3.0, distance_m / speed) * time_scale, 4.0 * time_scale)

    def status_at(self, elapsed_s: float) -> MissionStatus:
        """Trạng thái tự động tại thời điểm elapsed_s kể từ khi xuất phát."""
        if elapsed_s < self.flight_time_s:
            return MissionStatus.EN_ROUTE
        if elapsed_s < self.flight_time_s + self.drop_time_s:
            return MissionStatus.DROPPING
        return MissionStatus.DELIVERED

    def progress(self, elapsed_s: float) -> float:
        total = self.flight_time_s + self.drop_time_s
        return float(min(max(elapsed_s / total, 0.0), 1.0)) if total > 0 else 1.0
