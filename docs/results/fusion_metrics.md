# Đánh giá Decision Fusion (tự sinh bởi `report/fusion_eval.py`)

100 chuỗi: 70 chuỗi URFD (30 ngã + 40 sinh hoạt) + 30 lần thả đai thật trước camera (data/drops/).
Lớp dương = **NGÃ**. FusionConfig(countdown_s=15, standing_confirm_s=3, no_vision_policy="warn").
Đai: detector C++ của firmware (≥1.8 g, AI ≥ 0.5, nghiêng ≥ 30°, trước ≤ 65°); URFD không có gyro -> gx=gy=gz=0.
30 lần thả đai dùng kết quả đai THẬT (có AI, có gyro) ghi trong trials.csv ở mọi cấu hình.

## Cấu hình chính: đai no-ai trên URFD (gyro = 0 nên không dùng model AI)

### 100 chuỗi

| Đánh giá | N | Accuracy | Precision | Recall (Sensitivity) | Specificity | F1 | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|
| Belt-Only | 100 | 69.0% | 49.1% | 90.0% | 60.0% | 63.5% | 27 | 28 | 3 | 42 |
| Vision-Only (strict ≥ 50%) | 100 | 82.0% | 77.3% | 56.7% | 92.9% | 65.4% | 17 | 5 | 13 | 65 |
| Vision-Only (settled) | 100 | 83.0% | 78.3% | 60.0% | 92.9% | 67.9% | 18 | 5 | 12 | 65 |
| Decision Fusion (Strict SOS-only) | 100 | 84.0% | 93.8% | 50.0% | 98.6% | 65.2% | 15 | 1 | 15 | 69 |
| Proposed Fusion (SOS + WARN) | 100 | 82.0% | 80.0% | 53.3% | 94.3% | 64.0% | 16 | 4 | 14 | 66 |

### 70 chuỗi URFD

| Đánh giá | N | Accuracy | Precision | Recall (Sensitivity) | Specificity | F1 | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|
| Belt-Only | 70 | 78.6% | 69.2% | 90.0% | 70.0% | 78.3% | 27 | 12 | 3 | 28 |
| Vision-Only (strict ≥ 50%) | 70 | 74.3% | 77.3% | 56.7% | 87.5% | 65.4% | 17 | 5 | 13 | 35 |
| Vision-Only (settled) | 70 | 75.7% | 78.3% | 60.0% | 87.5% | 67.9% | 18 | 5 | 12 | 35 |
| Decision Fusion (Strict SOS-only) | 70 | 77.1% | 93.8% | 50.0% | 97.5% | 65.2% | 15 | 1 | 15 | 39 |
| Proposed Fusion (SOS + WARN) | 70 | 74.3% | 80.0% | 53.3% | 90.0% | 64.0% | 16 | 4 | 14 | 36 |

Kết quả fusion 100 chuỗi: {'SOS': 16, 'WARN': 4, 'IGNORED': 35, 'NONE': 45}.

Chuỗi sai của Proposed Fusion:  
FN (14): fall-03, fall-08, fall-09, fall-10, fall-13, fall-17, fall-18, fall-20, fall-21, fall-23, fall-25, fall-27, fall-29, fall-30  
FP (4): adl-22, adl-23, adl-30, adl-32

Chuỗi sai của Belt-Only:  
FN (3): fall-08, fall-09, fall-10  
FP (28): adl-22, adl-23, adl-25, adl-27, adl-29, adl-30, adl-31, adl-32, adl-33, adl-35, adl-39, adl-40, drop-01, drop-02, drop-03, drop-04, drop-05, drop-07, drop-08, drop-09, drop-10, drop-16, drop-19, drop-23, drop-24, drop-26, drop-27, drop-29

## Vì sao không dùng AI trên URFD: đối chứng gyro = 0 trên SisFall

| Đai trên SisFall | Bản ghi ngã được báo | ADL bị báo nhầm |
|---|---|---|
| Có AI, gyro thật | 96.0% | 0.7% |
| Có AI, gyro = 0 | 0.0% | 0.0% |
| Không AI (no-ai) | 97.9% | 3.6% |

Model Edge Impulse dựa nhiều vào gyro: điền 0 làm model gần như không bao giờ báo ngã.

## Kiểm tra độ nhạy: đai có AI, gyro = 0 trên URFD

### 100 chuỗi

| Đánh giá | N | Accuracy | Precision | Recall (Sensitivity) | Specificity | F1 | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|
| Belt-Only | 100 | 54.0% | 0.0% | 0.0% | 77.1% | — | 0 | 16 | 30 | 54 |
| Vision-Only (strict ≥ 50%) | 100 | 82.0% | 77.3% | 56.7% | 92.9% | 65.4% | 17 | 5 | 13 | 65 |
| Vision-Only (settled) | 100 | 83.0% | 78.3% | 60.0% | 92.9% | 67.9% | 18 | 5 | 12 | 65 |
| Decision Fusion (Strict SOS-only) | 100 | 70.0% | — | 0.0% | 100.0% | — | 0 | 0 | 30 | 70 |
| Proposed Fusion (SOS + WARN) | 100 | 70.0% | — | 0.0% | 100.0% | — | 0 | 0 | 30 | 70 |

### 70 chuỗi URFD

| Đánh giá | N | Accuracy | Precision | Recall (Sensitivity) | Specificity | F1 | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|
| Belt-Only | 70 | 57.1% | — | 0.0% | 100.0% | — | 0 | 0 | 30 | 40 |
| Vision-Only (strict ≥ 50%) | 70 | 74.3% | 77.3% | 56.7% | 87.5% | 65.4% | 17 | 5 | 13 | 35 |
| Vision-Only (settled) | 70 | 75.7% | 78.3% | 60.0% | 87.5% | 67.9% | 18 | 5 | 12 | 35 |
| Decision Fusion (Strict SOS-only) | 70 | 57.1% | — | 0.0% | 100.0% | — | 0 | 0 | 30 | 40 |
| Proposed Fusion (SOS + WARN) | 70 | 57.1% | — | 0.0% | 100.0% | — | 0 | 0 | 30 | 40 |

## Ghi chú phương pháp

- Gia tốc URFD: nội suy tuyến tính về 50 Hz, quay về hệ SisFall (ax, −ay, −az), đệm 3 s đầu/cuối bằng mẫu đầu/cuối; giả định t = 0 của file gia tốc trùng khung video đầu.
- *strict ≥ 50%*: camera báo NẰM (sau làm mượt) ở ≥ 50% khung nằm thật; chuỗi không có khung nằm thật thì tính trên mọi khung. *settled*: tư thế làm mượt ở khung cuối chuỗi là NẰM.
- Fusion: tin impact đến 2.5 s sau đỉnh; tư thế camera phát lại 15 FPS theo timeline thật, hết video giữ tư thế cuối; *Strict SOS-only* chỉ tính SOS, *Proposed* tính SOS hoặc WARN là báo ngã.
- 30 lần thả: camera = STANDING; kết quả mô phỏng khớp với quyết định thật của server trong drops.log.
