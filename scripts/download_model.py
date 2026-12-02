"""
Tải trọng số YOLOv8 pretrained (COCO) vào thư mục models/.

  python scripts/download_model.py                 # yolov8n.pt
  python scripts/download_model.py --name yolov8s.pt

Cách tải: dùng Ultralytics nếu đã cài; nếu không, tải trực tiếp từ GitHub Releases.
Cần Internet. Nếu không có mạng, hãy tải file thủ công rồi đặt vào models/.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import get_settings  # noqa: E402

BASE_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/{name}"
VALID = {"yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="yolov8n.pt", choices=sorted(VALID))
    ap.add_argument("--force", action="store_true", help="Tải lại dù file đã tồn tại")
    args = ap.parse_args()

    dest = get_settings().models_dir / args.name
    if dest.exists() and not args.force:
        print(f"Đã có sẵn: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    url = BASE_URL.format(name=args.name)
    print(f"Đang tải {url} ...")
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        if tmp.stat().st_size < 1_000_000:
            raise OSError("File tải về quá nhỏ, có thể không hợp lệ")
        tmp.replace(dest)
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        tmp.unlink(missing_ok=True)
        print(f"LỖI: không tải được ({e}).\n"
              f"Hãy tải thủ công từ {url}\nrồi đặt vào: {dest}", file=sys.stderr)
        return 1
    print(f"Xong: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
