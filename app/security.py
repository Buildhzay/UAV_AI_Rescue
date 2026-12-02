"""
Xác thực bằng token (thuần Python, không phụ thuộc FastAPI).

  UAV_API_TOKEN   token cho người vận hành: REST /api/*, WebSocket /ws/ui
  UAV_NODE_TOKEN  token cho UAV Node kết nối /ws/uav (mặc định = UAV_API_TOKEN nếu không đặt riêng)

Để trống = KHÔNG xác thực (chỉ phù hợp demo trên localhost). Khi mở ra mạng ngoài PHẢI đặt token và dùng HTTPS
(reverse proxy) vì token đi qua đường truyền; token UAV gửi trong thông điệp `hello` đầu tiên, không đặt trong URL.
Trình duyệt: mở  http://host:8000/?token=...  một lần, server đặt cookie HttpOnly + SameSite=Strict.
"""
from __future__ import annotations

import hmac
from dataclasses import dataclass
from typing import Mapping

COOKIE_NAME = "uav_token"


def token_matches(expected: str, provided: str | None) -> bool:
    """So sánh thời gian hằng số. `expected` rỗng = tắt xác thực = luôn đúng."""
    if not expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(expected.encode("utf-8"), provided.encode("utf-8"))


def extract_token(headers: Mapping[str, str], cookies: Mapping[str, str] | None = None) -> str | None:
    """Lấy token từ `Authorization: Bearer`, `X-API-Key` hoặc cookie."""
    auth = headers.get("authorization") or headers.get("Authorization") or ""
    if auth[:7].lower() == "bearer ":
        return auth[7:].strip() or None
    key = headers.get("x-api-key") or headers.get("X-API-Key")
    if key:
        return key.strip() or None
    if cookies:
        return cookies.get(COOKIE_NAME) or None
    return None


@dataclass(frozen=True)
class AuthConfig:
    api_token: str = ""
    node_token: str = ""

    @classmethod
    def from_settings(cls, settings) -> "AuthConfig":
        api = (getattr(settings, "api_token", "") or "").strip()
        node = (getattr(settings, "node_token", "") or "").strip() or api
        return cls(api, node)

    @property
    def operator_enabled(self) -> bool:
        return bool(self.api_token)

    @property
    def node_enabled(self) -> bool:
        return bool(self.node_token)

    def check_operator(self, provided: str | None) -> bool:
        return token_matches(self.api_token, provided)

    def check_node(self, provided: str | None) -> bool:
        return token_matches(self.node_token, provided)
