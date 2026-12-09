# Kết quả đánh giá

Tạo lúc 2026-12-09 15:28 bằng `python evaluate.py`.

## 1. Phát hiện ngáp mức video, tập test (48 video, 14 người, 17 video có ngáp)

Ngưỡng mặc định của web (độ nhạy Vừa), không chỉnh trên test. Video có >= 1 lần báo ngáp = dự đoán có ngáp.

| phuong_phap                     |   accuracy |   precision |   recall |    F1 |   TP |   FP |   FN |   TN |   bao_nham_tren_video_noi |
|:--------------------------------|-----------:|------------:|---------:|------:|-----:|-----:|-----:|-----:|--------------------------:|
| Landmark + ngưỡng               |      0.875 |       1     |    0.647 | 0.786 |   11 |    0 |    6 |   31 |                         0 |
| Blendshape + ngưỡng             |      0.875 |       1     |    0.647 | 0.786 |   11 |    0 |    6 |   31 |                         0 |
| Kết hợp (landmark + blendshape) |      0.854 |       1     |    0.588 | 0.741 |   10 |    0 |    7 |   31 |                         0 |
| CNN MobileNetV3-S               |      0.875 |       0.923 |    0.706 | 0.8   |   12 |    1 |    5 |   30 |                         1 |
| Kết hợp + CNN MobileNetV3-S     |      0.875 |       1     |    0.647 | 0.786 |   11 |    0 |    6 |   31 |                         0 |
| CNN MobileNetV3-L               |      0.875 |       1     |    0.647 | 0.786 |   11 |    0 |    6 |   31 |                         0 |
| Kết hợp + CNN MobileNetV3-L     |      0.854 |       1     |    0.588 | 0.741 |   10 |    0 |    7 |   31 |                         0 |
| CNN ResNet18                    |      0.917 |       1     |    0.765 | 0.867 |   13 |    0 |    4 |   31 |                         0 |
| Kết hợp + CNN ResNet18          |      0.875 |       1     |    0.647 | 0.786 |   11 |    0 |    6 |   31 |                         0 |

## 2. Cảnh báo buồn ngủ / mất tập trung trên tập test

YawDD không quay cảnh ngủ gật, nên mọi lần báo **buồn ngủ** ở đây coi là báo nhầm. Báo **mất tập trung** có thể đúng (người trong video có quay đầu, nhìn gương).

| phuong_phap                     |   video |   phut |   bao_buon_ngu |   bao_mat_tap_trung |   giay_buon_ngu |   giay_mat_tap_trung |   buon_ngu_moi_phut |
|:--------------------------------|--------:|-------:|---------------:|--------------------:|----------------:|---------------------:|--------------------:|
| Landmark + ngưỡng               |      48 |  17.21 |              6 |                   4 |           46.98 |                  4.8 |                0.35 |
| Blendshape + ngưỡng             |      48 |  17.21 |              1 |                   4 |            5.61 |                  4.8 |                0.06 |
| Kết hợp (landmark + blendshape) |      48 |  17.21 |              5 |                   4 |           23.99 |                  4.8 |                0.29 |
| CNN MobileNetV3-S               |      48 |  17.21 |              1 |                   4 |            5.61 |                  4.8 |                0.06 |
| Kết hợp + CNN MobileNetV3-S     |      48 |  17.21 |              4 |                   4 |           21.79 |                  4.8 |                0.23 |
| CNN MobileNetV3-L               |      48 |  17.21 |              1 |                   4 |            5.61 |                  4.8 |                0.06 |
| Kết hợp + CNN MobileNetV3-L     |      48 |  17.21 |              4 |                   4 |           23.19 |                  4.8 |                0.23 |
| CNN ResNet18                    |      48 |  17.21 |              1 |                   4 |            5.61 |                  4.8 |                0.06 |
| Kết hợp + CNN ResNet18          |      48 |  17.21 |              3 |                   4 |           20.99 |                  4.8 |                0.17 |

## 3. Dash: camera trên taplo, góc khác lúc train (29 video, mỗi video đều có đoạn ngáp)

Chỉ tính được recall (tỉ lệ video phát hiện được ít nhất 1 lần ngáp).

| phuong_phap                     |   video_phat_hien |   video |   recall |
|:--------------------------------|------------------:|--------:|---------:|
| Landmark + ngưỡng               |                25 |      29 |    0.862 |
| Blendshape + ngưỡng             |                21 |      29 |    0.724 |
| Kết hợp (landmark + blendshape) |                24 |      29 |    0.828 |
| CNN MobileNetV3-S               |                25 |      29 |    0.862 |
| Kết hợp + CNN MobileNetV3-S     |                25 |      29 |    0.862 |
| CNN MobileNetV3-L               |                25 |      29 |    0.862 |
| Kết hợp + CNN MobileNetV3-L     |                26 |      29 |    0.897 |
| CNN ResNet18                    |                26 |      29 |    0.897 |
| Kết hợp + CNN ResNet18          |                25 |      29 |    0.862 |

## 4. Khớp cụm trên tập test

So cụm mô hình dự đoán với cụm K-means (đặc trưng ResNet18 ImageNet, cùng cách lúc train). Đây là mức mô hình học lại được cách gom nhóm, KHÔNG phải độ chính xác so với nhãn người gán.

| mo_hinh       | run                   |   mau_test |   khop_cum |   F1_theo_cum |   recall_cum_ha_mieng |
|:--------------|:----------------------|-----------:|-----------:|--------------:|----------------------:|
| MobileNetV3-S | mobilenet_v3_small_k4 |       1205 |      0.627 |         0.629 |                 0.831 |
| MobileNetV3-L | mobilenet_v3_large_k4 |       1205 |      0.651 |         0.667 |                 0.746 |
| ResNet18      | resnet18_k4           |       1205 |      0.737 |         0.757 |                 0.915 |

## 5. Kích thước và tốc độ encoder ONNX (laptop, CPU 1 luồng, onnxruntime)

| mo_hinh       |   tham_so_trieu |   encoder_MB |   ms_moi_anh_CPU_1_luong |
|:--------------|----------------:|-------------:|-------------------------:|
| MobileNetV3-S |            1.15 |         3.72 |                     1.33 |
| MobileNetV3-L |            3.34 |        11.88 |                     3.46 |
| ResNet18      |           11.37 |        44.7  |                    16.34 |

Tốc độ trên trình duyệt / điện thoại: đo bằng bảng *Hiệu năng* trong web app rồi xuất JSON.
