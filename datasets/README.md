# datasets/

Đặt dataset đánh giá/huấn luyện ở đây (không commit lên Git).

Định dạng YOLO chuẩn (một class `person`):

```
datasets/my_uav_people/
├── data.yaml            # path, train/val, names: {0: person}
├── images/{train,val}/*.jpg
└── labels/{train,val}/*.txt   # mỗi dòng: class cx cy w h (chuẩn hóa 0-1)
```

Dataset công khai phù hợp để thử (tự tải, kiểm tra giấy phép trước khi dùng):
VisDrone-DET, HERIDAL (người trong ảnh UAV cứu hộ), SARD (Search and Rescue Dataset),
TinyPerson, Roboflow Universe (tìm "aerial person detection").

Đánh giá: `python scripts/evaluate.py --dataset datasets/my_uav_people --split val`
Huấn luyện (khuyến nghị Google Colab có GPU):
`yolo detect train data=datasets/my_uav_people/data.yaml model=yolov8n.pt imgsz=640 epochs=50`
