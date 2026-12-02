# models/

Thư mục chứa trọng số mô hình (không commit lên Git).

| File | Nguồn |
|------|-------|
| `yolov8n.pt` / `yolov8s.pt` | `python scripts/download_model.py` (YOLOv8 pretrained trên COCO) |
| `yolov8n.onnx`, `yolov8n_fp16.onnx`, `yolov8n_int8.onnx` | `python scripts/export_model.py` |
| `best.pt` (tùy chọn) | Model tự huấn luyện (vd trên Google Colab), đặt `UAV_MODEL_PATH=models/best.pt` |

YOLOv8 pretrained phát hiện class `person` (id 0) của COCO. Chưa được tinh chỉnh cho
ảnh UAV nhìn từ trên cao — độ chính xác thực tế phải đo bằng `scripts/evaluate.py`
trên dữ liệu của bạn; **không có con số mAP nào được tuyên bố sẵn trong dự án này.**
