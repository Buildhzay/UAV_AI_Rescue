# UAV AI Rescue — Hệ thống UAV trinh sát cứu hộ dùng AI

Hệ thống demo chạy được trên máy tính cá nhân: UAV (mô phỏng) truyền video → tiền xử lý OpenCV →
phát hiện người bằng YOLOv8 → theo dõi (ByteTrack) → ước lượng tọa độ → trung tâm chỉ huy hiển thị
cảnh báo/bản đồ → người vận hành xác nhận và tạo nhiệm vụ thả vật phẩm (mô phỏng) → lưu lịch sử vào SQLite.

> ## ⚠️ Những điều cần biết (trung thực)
> - **Mọi tọa độ GPS trong demo là MÔ PHỎNG** (mặc định quanh Huế) và được gắn cờ `is_simulated`.
> - **Tọa độ UAV ≠ tọa độ nạn nhân.** Nạn nhân chỉ có *tọa độ ước lượng* (chiếu từ pixel xuống mặt đất, kèm
>   độ bất định) hoặc *tọa độ đã xác minh* (do người vận hành nhập). Hai loại được lưu ở cột riêng.
> - **mAP50 = 85% và 30 FPS chỉ là MỤC TIÊU THIẾT KẾ**, chưa được xác nhận. Dự án không có sẵn con số nào;
>   hãy tự đo bằng `scripts/evaluate.py` và `scripts/benchmark.py` (xem mục 7).
> - Thả vật phẩm **chỉ là mô phỏng phần mềm**. Không có mã điều khiển phần cứng/tải trọng thật.
> - Video demo đi kèm là **ảnh đồ họa tổng hợp**; YOLOv8 pretrained thường không nhận ra hình người vẽ tay.
>   Để thấy YOLO hoạt động, dùng video thật (mục 5) hoặc detector `simulated` (không phải AI) để chạy thử luồng.

## 1. Kiến trúc

```
┌─────────── UAV Node (app/services/uav_node.py) ───────────┐        ┌──────── Command Center (FastAPI) ────────┐
│ VideoSource → Preprocessor → Detector(YOLOv8) → Tracker   │  WS    │ /ws/uav  → DetectionService → SQLite      │
│            → Localizer → Telemetry giả lập                │ ─────▶ │ REST /api/*   MissionService (state machine)│
│ (chạy chung tiến trình ở chế độ local, hoặc tách riêng)   │ ◀───── │ /ws/ui   → Giao diện web (8 trang + bản đồ)│
└────────────────────────────────────────────────────────────┘ lệnh   └────────────────────────────────────────────┘
```

| Module (đề bài) | File |
|---|---|
| 1. Video input (file/webcam/RTSP, play/pause/stop, báo lỗi) | `app/core/video_source.py` |
| 2. Tiền xử lý (resize, CLAHE, độ sáng/tương phản, khử nhiễu; bật/tắt từng bộ lọc) | `app/core/image_preprocessing.py` |
| 3. Phát hiện người (YOLOv8 `.pt`/ONNX, ngưỡng conf/IoU, chỉ lớp `person`) | `app/core/detector.py` |
| 4. Tracking (ByteTrack + Hungarian, ưu tiên cứu hộ) | `app/core/tracker.py` |
| 5. Định vị (chiếu mặt đất từ GPS/độ cao/HFOV/gimbal) | `app/core/localization.py` |
| 6. Trung tâm chỉ huy (8 trang) | `app/ui/static/*` |
| 7. Truyền thời gian thực, tự kết nối lại | `app/api/*`, `app/uav_client.py` |
| 8. Mô phỏng thả vật phẩm | `app/core/rescue_simulator.py`, `app/services/mission_service.py` |
| 9. SQLite (phiên bay, nạn nhân, detection, nhiệm vụ, telemetry, hiệu năng) | `app/database/*` |
| 10. Tối ưu model (FP16, ONNX, INT8) | `scripts/export_model.py` |
| Đánh giá mAP / benchmark | `app/core/evaluation.py`, `scripts/evaluate.py`, `scripts/benchmark.py` |

Dự phòng khi thiếu thư viện: `detector=auto` thử YOLO → ONNX → HOG (OpenCV, **không phải AI**) → simulated.
Giao diện luôn hiển thị backend đang dùng và cảnh báo nếu không phải YOLOv8.

**Lựa chọn giao diện:** dùng FastAPI + trang web tĩnh (HTML/JS/CSS thuần, không cần build Node) thay vì Streamlit,
vì cần video MJPEG, WebSocket và bản đồ thời gian thực mượt hơn Streamlit; vẫn chạy bằng 1 lệnh.

## 2. Cài đặt

Yêu cầu: Python 3.10+ (đã kiểm thử trên 3.13).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate

# (Khuyến nghị) cài PyTorch trước:
#   CPU : pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
#   GPU : chọn đúng bản CUDA tại https://pytorch.org/get-started/locally/
pip install -r requirements.txt

cp .env.example .env          # tùy chọn; mọi giá trị đều có mặc định
python scripts/download_model.py          # tải yolov8n.pt (cần Internet)
python scripts/make_demo_video.py         # tạo video demo tổng hợp + ground truth (nếu chưa có)
```

Không có GPU NVIDIA: hệ thống tự dùng CPU (`UAV_DEVICE=auto`). Bản đồ dùng Leaflet/OSM tải qua Internet;
khi offline nền bản đồ không tải được nhưng marker vẫn hiển thị đúng vị trí.

## 3. Chạy hệ thống

```bash
python run.py --autostart            # demo 1 lệnh, mở http://127.0.0.1:8000
python run.py --detector simulated   # chạy thử luồng đầy đủ không cần AI (KHÔNG phải AI)
python run.py --source 0             # webcam
python run.py --source path/to/drone.mp4 --detector yolo --model models/yolov8n.pt
```

Chạy tách UAV và trung tâm chỉ huy (mô phỏng truyền dữ liệu qua mạng):

```bash
python run.py server                 # terminal 1: trung tâm chỉ huy
python run.py uav                    # terminal 2: UAV Node, tự kết nối lại nếu mất kết nối
```

API tương tác: http://127.0.0.1:8000/docs

## 4. Kịch bản trình diễn (5 phút)

1. **Dashboard** → nhấn *Start session*. Quan sát FPS, độ trễ, backend (có nhãn nếu không phải YOLO).
2. **Live Monitoring** → video có bounding box + ID + confidence; thử bật/tắt CLAHE/khử nhiễu, kéo ngưỡng conf/IoU
   (áp dụng ngay), tạm dừng/tiếp tục video.
3. **Victim Detection** → nạn nhân mới sinh cảnh báo đỏ; cùng 1 người = 1 bản ghi (không trùng). Đánh dấu *ưu tiên*.
4. **Rescue Map** → vị trí UAV, đường bay, nạn nhân (ước lượng vs đã xác minh, vòng bất định).
5. **Rescue Missions** → chọn nạn nhân, chọn vật phẩm (giới hạn tải trọng 2 kg), xác nhận → nhiệm vụ chạy
   `created → en_route → dropping → delivered → completed`; nạn nhân chuyển sang `rescued`.
6. **Flight History** → xem lại phiên, xuất CSV. **AI Model Performance** → kết quả benchmark/evaluation đã lưu.

## 5. Dữ liệu và model

- `models/` — trọng số (xem `models/README.md`). `datasets/` — dataset YOLO để đánh giá (xem `datasets/README.md`).
- Với video UAV thật, đặt vào `data/videos/` rồi chọn trong *System Settings* (hoặc `--source`).
- Muốn độ chính xác tốt trên ảnh nhìn từ trên cao, nên fine-tune (vd Google Colab) rồi đặt `UAV_MODEL_PATH=models/best.pt`.

## 6. Kiểm thử

```bash
python -m pytest -q
```

Bao gồm: detector, tracker, localization, database, services (chống trùng, state machine nhiệm vụ),
và `tests/test_api.py` (REST + WebSocket; tự `skip` nếu chưa cài `fastapi`/`httpx`).

## 7. Đo hiệu năng và độ chính xác thật

```bash
python scripts/benchmark.py --backend yolo --model models/yolov8n.pt --imgsz 640 320 --frames 300
python scripts/evaluate.py --dataset datasets/my_uav_people --split val --backend yolo --model models/yolov8n.pt --conf 0.001
python scripts/export_model.py --model models/yolov8n.pt --formats onnx onnx_fp16 onnx_int8   # đo size + FPS (+ mAP nếu có --dataset)
```

Kết quả được lưu vào `data/benchmarks/` và bảng `performance_stats`, hiển thị ở trang *AI Model Performance*.
Nếu chưa đạt 30 FPS: giảm `imgsz`, dùng YOLOv8n, tăng `UAV_FRAME_SKIP`, dùng GPU, thử ONNX/FP16/INT8
— và **đo lại**, vì lượng tử hóa không phải lúc nào cũng nhanh hơn trên mọi phần cứng.

## 8. Cấu hình

Xem `.env.example` (host/port, nguồn video, detector, ngưỡng, vị trí UAV mô phỏng, tốc độ nhiệm vụ).
Không có API key/bí mật nào trong mã nguồn; không dùng đường dẫn tuyệt đối.

## Windows chặn PyTorch (`WinError 4551`, Application Control)

Triệu chứng: `OSError ... shm.dll ... Application Control policy has blocked this file`. Đây là chính sách
bảo mật của máy, không phải lỗi dự án. Hệ thống không còn bị sập: `UAV_DETECTOR=auto` tự bỏ qua YOLO/torch
và thử ONNX rồi HOG (giao diện luôn ghi rõ backend đang dùng). Để vẫn chạy YOLOv8 thật mà **không cần torch**:

1. Trên máy khác hoặc Google Colab (nơi torch chạy được), xuất model sang ONNX:
   ```python
   from ultralytics import YOLO
   YOLO("yolov8n.pt").export(format="onnx", imgsz=640, opset=12)
   ```
2. Chép `yolov8n.onnx` vào `models/` trên máy bị chặn (chỉ cần `onnxruntime`, không cần torch).
3. Chạy: `python run.py --detector onnx --model models/yolov8n.onnx`
   và đo: `python scripts/benchmark.py --backend onnx --model models/yolov8n.onnx`.

Cách khác: nhờ quản trị viên cho phép các DLL của PyTorch trong chính sách Application Control.
Trên PowerShell, đặt `$env:PYTHONUTF8='1'` trước khi chạy script để tránh lỗi mã hóa tiếng Việt.

## Xác thực và giao thức truyền UAV ↔ trung tâm

**Xác thực token** (mặc định TẮT, chỉ phù hợp localhost). Đặt trong `.env` hoặc biến môi trường:

| Biến | Bảo vệ |
|---|---|
| `UAV_API_TOKEN` | REST `/api/*` (trừ `/api/health`) và WebSocket `/ws/ui` — gửi bằng `Authorization: Bearer ...` hoặc `X-API-Key` |
| `UAV_NODE_TOKEN` | WebSocket `/ws/uav` (nếu bỏ trống sẽ dùng `UAV_API_TOKEN`) |

- Trình duyệt: mở `http://host:8000/?token=<UAV_API_TOKEN>` một lần; server đặt cookie `HttpOnly`, `SameSite=Strict`.
- UAV: `UAV_NODE_TOKEN=... python run.py uav` (hoặc `--token`). Token gửi trong thông điệp `hello` đầu tiên
  (không đặt trong URL để khỏi lộ vào log); sai/thiếu trong 5 giây → bị từ chối, không chiếm chỗ của UAV hợp lệ.
- Token không bao giờ xuất hiện trong `/api/config` hay `repr(settings)`. Token đi qua mạng dạng rõ nếu dùng HTTP:
  khi mở ra ngoài localhost **bắt buộc** đặt sau HTTPS/WSS (reverse proxy). Đây là xác thực dùng chung đơn giản,
  chưa có tài khoản/phân quyền theo người dùng.

**Frame video nhị phân** (`app/protocol.py`): frame gửi dạng WebSocket binary = tiêu đề 21 byte + JPEG thô,
thay cho base64-trong-JSON (nhỏ hơn ~25% và bỏ chi phí encode/decode JSON). Các thông điệp khác vẫn là JSON text;
server vẫn nhận frame base64 kiểu cũ nên tương thích ngược. Chế độ local không còn mã hóa base64 cho frame.

## 9. Giới hạn đã biết

- Định vị giả định mặt đất phẳng và sai số GPS/góc nhìn nhỏ; độ bất định được tính nhưng chưa hiệu chuẩn camera thật.
- Tracker không dùng nhận dạng lại (Re-ID) nên người rời khung rồi quay lại có thể nhận ID mới
  (service gộp theo khoảng cách địa lý để giảm trùng lặp).
- SQLite phù hợp demo một máy; triển khai thật cần CSDL máy chủ, xác thực người dùng và HTTPS.
- Mới hỗ trợ MỘT UAV kết nối cùng lúc (UAV thứ hai bị từ chối); nhiều UAV cần tách phiên/bản đồ theo `node_id`.
- Chưa kiểm thử trên UAV/camera thật.
