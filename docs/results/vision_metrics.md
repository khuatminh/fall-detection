# Đánh giá thị giác máy tính (tự sinh bởi `report/vision_eval.py`)

Dữ liệu URFD, nửa RGB 320×240 của camera cam0; lớp dương = **NẰM**; khung nhãn 0 (đang ngã) bị bỏ qua.
Chỉ số theo từng khung hình, sau bộ làm mượt (đúng đầu ra hệ thống gửi cho fusion).
Không làm mượt (ảnh gốc): Accuracy 85.3%, Precision 86.6%, Recall 46.0%.
Bộ làm mượt CŨ (đếm lại khi mất dấu 1 khung, ảnh gốc): Accuracy 80.7%, Precision 87.7%, Recall 23.0%.

| Điều kiện | Accuracy | Precision | Recall | F1 | Phát hiện người | Chuỗi ngã được xác nhận | ADL báo nhầm NẰM | ms/khung (TB · p95) |
|---|---|---|---|---|---|---|---|---|
| Gốc | 86.0% | 90.6% | 46.6% | 61.6% | 80.9% | 17/30 | 4/24 | 11.0 · 19.5 |
| Thiếu sáng | 81.2% | 85.4% | 26.3% | 40.2% | 51.9% | 12/30 | 3/24 | 10.8 · 18.5 |
| Nhiễu ảnh | 80.7% | 84.9% | 24.2% | 37.7% | 55.6% | 11/30 | 3/24 | 10.8 · 18.6 |
| Nhòe chuyển động | 80.6% | 71.5% | 32.2% | 44.4% | 39.4% | 16/30 | 5/24 | 11.0 · 18.9 |
| Xa / độ phân giải thấp | 75.4% | 48.4% | 36.1% | 41.4% | 76.2% | 15/30 | 12/24 | 11.3 · 19.8 |
| Che khuất nửa dưới | 72.2% | 24.2% | 7.3% | 11.2% | 41.2% | 2/30 | 9/24 | 10.9 · 19.0 |

*Chuỗi ngã được xác nhận*: camera báo NẰM ở ≥ 50% số khung người thật sự nằm trên sàn.
*ADL báo nhầm NẰM*: trong các video sinh hoạt không có lúc nằm, camera báo NẰM ít nhất một lần.
Thời gian/khung đo trên máy chạy script (MediaPipe Pose Full, CPU).
