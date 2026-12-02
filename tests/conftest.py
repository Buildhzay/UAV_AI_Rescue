"""Fixtures dùng chung. Mọi test dùng CSDL/thư mục tạm — không đụng tới dữ liệu thật trong data/."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEMO_VIDEO = ROOT / "data" / "videos" / "demo_flood_synthetic.mp4"
DEMO_GT = DEMO_VIDEO.with_suffix(".gt.json")


@pytest.fixture
def settings(tmp_path):
    from app.config import Settings

    s = Settings()
    s.data_dir = tmp_path
    s.db_path = tmp_path / "test.db"
    s.mission_time_scale = 0.05
    s.ensure_dirs()
    return s


@pytest.fixture
def db(tmp_path):
    from app.database.database import Database

    d = Database(tmp_path / "t.db")
    yield d
    d.close()


@pytest.fixture
def repo(db):
    from app.database.repository import Repository

    return Repository(db)


@pytest.fixture
def demo_video():
    if not DEMO_VIDEO.exists() or not DEMO_GT.exists():
        pytest.skip("Chưa có video demo: chạy python scripts/make_demo_video.py")
    return DEMO_VIDEO


@pytest.fixture
def blank_frame():
    import numpy as np

    return np.full((480, 640, 3), 90, dtype=np.uint8)
