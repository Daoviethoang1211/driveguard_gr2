# DriveGuard: giám sát người lái thời gian thực trên điện thoại

Web app (PWA) dùng camera trước của điện thoại để phát hiện **buồn ngủ** (nhắm mắt lâu, PERCLOS, gục đầu), **mệt mỏi** (ngáp) và **mất tập trung** (quay/cúi đầu, rời khỏi camera), rồi cảnh báo ngay bằng còi, rung và màn hình. **Toàn bộ xử lý chạy trên máy**, hình ảnh không được gửi đi đâu, và sau lần mở đầu app vẫn chạy khi không có mạng.

Luồng xử lý:

```
camera trước ─► MediaPipe Face Landmarker (478 điểm, 52 blendshape, tư thế đầu)
              ├─► EAR, MAR, yaw/pitch ──────────────────────────────┐
              ├─► blendshape eyeBlink, jawOpen ─────────────────────┤
              └─► cắt mặt 160×160 ─► CNN (MobileNetV3/ResNet18, ONNX)─┤  5 ảnh/s, cửa sổ 1,6 s
                                                                    ▼
                    logic thời gian (js/detector.js): nhắm mắt ≥ 1,5 s, PERCLOS 60 s,
                    ngáp ≥ 1 s, quay/cúi đầu ≥ 2 s, mất mặt ≥ 2,5 s
                                                                    ▼
                               cảnh báo: còi · rung (Android) · màn hình · lịch sử
```

## Cấu trúc

```
index.html, css/style.css     giao diện
js/app.js                     camera/video, vẽ landmark, cảnh báo, lịch sử, đo hiệu năng
js/detector.js                logic theo thời gian (không phụ thuộc trình duyệt, test bằng Node)
js/cnn.js, js/facecrop.js     chạy CNN bằng ONNX Runtime Web; cắt mặt y hệt lúc train
models/face_landmarker.task   MediaPipe (3,6 MB)
models/cnn/<id>/              encoder.onnx, head.onnx, model.json   (do training/export.py --deploy sinh ra)
models/cnn/index.json         danh sách mô hình CNN, mô hình mặc định
vendor/                       MediaPipe Tasks Vision 0.10.14, ONNX Runtime Web 1.22 (WASM), không cần CDN
sw.js, manifest.webmanifest   PWA: cài lên màn hình chính, chạy offline
tests/                        test Node cho detector.js và phép cắt mặt
training/                     chuẩn bị dữ liệu YawDD, gom cụm, train, export, đánh giá (Python)
```

## Chạy trên điện thoại

Trình duyệt chỉ cho dùng camera trên trang **HTTPS** hoặc `localhost`.

**Cách dùng khi demo: GitHub Pages**
1. Đẩy thư mục lên một repo GitHub. Không đẩy dữ liệu: `.gitignore` đã loại `DATASET_YawDD/`, `training/data/`, `training/runs/`, `*.pt`.
2. Vào repo, chọn **Settings → Pages → Deploy from a branch**, chọn nhánh `main` và thư mục `/ (root)`. Khoảng 1 phút sau sẽ có link `https://<user>.github.io/<repo>/`.
3. Mở link trên điện thoại (Chrome Android / Safari iOS) và cho phép dùng camera.
4. Chọn **Thêm vào màn hình chính**. Từ đó app mở toàn màn hình như một app bình thường. Mô hình được lưu trong máy nên lần sau không cần mạng.

Có thể dùng Netlify Drop thay cho GitHub Pages: kéo thả cả thư mục vào app.netlify.com/drop.

**Thử nhanh khi đang phát triển (Android, cáp USB)**
```bash
python -m http.server 8000                 # trên laptop, trong thư mục dự án
```
Bật *USB debugging* trên điện thoại. Trên laptop mở `chrome://inspect` → **Port forwarding** → `8000` → `localhost:8000`. Trên điện thoại mở `http://localhost:8000`. Trang này được coi là an toàn nên mở được camera, và console của điện thoại hiện ngay trong `chrome://inspect`.

Cách khác là tạo đường hầm HTTPS tạm bằng `cloudflared tunnel --url http://localhost:8000`. Cách này dùng được cho cả iPhone.

**Khi dùng**
- Đặt điện thoại trên giá đỡ, camera hướng vào mặt, đủ sáng.
- Bấm **Bắt đầu giám sát**. Trong 3 giây đầu hãy nhìn thẳng, mắt mở, miệng ngậm để app lấy mốc riêng cho người lái. Khung đang nhắm mắt hoặc há miệng sẽ bị bỏ qua.
- iPhone: phải chạm *Bắt đầu* thì mới phát được còi, và iPhone không rung được. Màn hình được giữ luôn sáng (Wake Lock).
- Nếu camera đứng hình, app báo **"Mất tín hiệu camera"** thay vì tiếp tục hiện trạng thái cũ.

## Khi nào cảnh báo (độ nhạy Vừa)

| Mức | Điều kiện | Cảnh báo |
|---|---|---|
| Buồn ngủ | nhắm mắt liên tục ≥ 1,5 s (chỉnh được); hoặc nhắm mắt rồi gục đầu hoặc mặt rời khung; hoặc PERCLOS ≥ 20% trong 60 s | còi lặp + rung + màn hình đỏ |
| Mất tập trung | quay đầu > 25° hoặc cúi/ngẩng > 20° so với mốc trong ≥ 2 s; hoặc không thấy mặt ≥ 2,5 s | còi lặp + rung |
| Mệt mỏi | ≥ 3 lần ngáp (há miệng ≥ 1 s) trong 5 phút, hoặc PERCLOS ≥ 12% | chuông 1 lần |

Một số quy tắc chống báo nhầm:
- Chớp mắt dưới 1,5 s không tính.
- Mất mặt dưới 0,5 s không xóa bộ đếm nhắm mắt.
- Khi cúi/quay đầu nhiều, mí mắt trông như nhắm nên không tính là nhắm mắt; trường hợp này được xử lý như mất tập trung.
- Trong lúc ngáp và 0,5 s sau đó, nhắm/nheo mắt không tính vào buồn ngủ. Quy tắc này được chọn dựa trên tập val, vì nó giảm khoảng một nửa số lần báo buồn ngủ nhầm.
- Cảnh báo được giữ thêm 1 s sau khi hết dấu hiệu để còi không bị ngắt quãng.

## Các chế độ quyết định (chọn trong Cài đặt, so sánh trực tiếp trên cùng khung)

| Chế độ | Mắt | Miệng (ngáp) |
|---|---|---|
| Landmark | EAR so với mốc | MAR so với mốc |
| Blendshape | `eyeBlink` của MediaPipe | `jawOpen` |
| CNN | `eyeBlink` (CNN chưa học được nhóm nhắm mắt) | xác suất cụm "há miệng" của CNN |
| Kết hợp (mặc định) | trung bình landmark và blendshape, giảm trọng số landmark khi đầu lệch > 15° | trung bình landmark, blendshape và CNN |

Có 3 mô hình CNN để chọn:
- **MobileNetV3-S** (3,7 MB, mặc định cho điện thoại)
- **MobileNetV3-L** (12 MB)
- **ResNet18** (45 MB, chậm, dùng để so sánh)

Bảng **Hiệu năng** đo FPS và độ trễ (trung bình, p95) của landmark và CNN ngay trên máy đang chạy, rồi xuất ra JSON để đưa vào báo cáo.

## Mô hình CNN và huấn luyện lại

Mô hình được huấn luyện theo kiểu **DeepCluster**:
1. Đặc trưng ResNet18 ImageNet của vùng mắt và vùng miệng, trừ đi mốc của từng người, được đưa qua PCA rồi gom bằng K-means với K = 4.
2. Kết quả gom cụm dùng làm nhãn giả để fine-tune encoder (MobileNetV3 / ResNet18) và TemporalHead trên cửa sổ 8 ảnh (1,6 s) đã trừ mốc.

Bốn cụm thu được là: bình thường, đầu lệch +9°, đầu lệch −6°, há miệng. Xem chi tiết trong [training/](training/).

Huấn luyện lại xong thì chỉ cần 2 lệnh để web dùng mô hình mới, không phải sửa code:
```bash
cd training
.venv\Scripts\activate
python train.py --k 4 --backbone mobilenet_v3_small --name mbv3s_v2      # vài phút trên GPU
python export.py runs/mbv3s_v2 --deploy --default                        # ONNX + kiểm tra khớp PyTorch + chép vào models/cnn/
python evaluate.py                                                       # số liệu cho báo cáo -> runs/eval/tom_tat.md
```
`export.py --deploy` làm mấy việc:
- sinh `model.json`, trong đó có cỡ ảnh, fps, số khung và ý nghĩa từng cụm, được tự suy ra từ chỉ số MAR và yaw;
- cập nhật `models/cnn/index.json`;
- tăng phiên bản cache trong `sw.js` để điện thoại tải mô hình mới.

Chỉ khi đổi **cách cắt ảnh** (`prepare_dataset.crop_matrix`) thì mới phải sửa `js/facecrop.js` cho giống.

## Kết quả (tập test: 14 người không có trong train, 48 video)

Toàn bộ số liệu nằm ở [training/runs/eval/tom_tat.md](training/runs/eval/tom_tat.md) và được tạo bằng `python evaluate.py`. Cách đánh giá:
- Mỗi phương pháp chạy **đúng logic của web** (`js/detector.js` chạy bằng Node).
- Dùng ngưỡng mặc định, không chỉnh ngưỡng trên test.
- Nhãn lấy từ tên video YawDD: Yawning/TalkingYawning là có ngáp, Normal/Talking là không.

**Phát hiện ngáp mức video:**

| Phương pháp | Accuracy | Precision | Recall | F1 | Báo buồn ngủ nhầm / phút |
|---|---|---|---|---|---|
| Landmark + ngưỡng | 0,875 | 1,00 | 0,65 | 0,786 | 0,35 |
| Blendshape + ngưỡng | 0,875 | 1,00 | 0,65 | 0,786 | 0,06 |
| Kết hợp (landmark + blendshape) | 0,854 | 1,00 | 0,59 | 0,741 | 0,29 |
| CNN MobileNetV3-S | 0,875 | 0,92 | 0,71 | 0,800 | 0,06 |
| CNN MobileNetV3-L | 0,875 | 1,00 | 0,65 | 0,786 | 0,06 |
| CNN ResNet18 | **0,917** | 1,00 | **0,76** | **0,867** | 0,06 |
| Kết hợp + CNN MobileNetV3-S | 0,875 | 1,00 | 0,65 | 0,786 | 0,23 |

**Mức khớp cụm trên test** (độ khớp với nhãn K-means, không phải độ chính xác so với nhãn người gán):

| Mô hình | Khớp cụm | Recall cụm há miệng |
|---|---|---|
| MobileNetV3-S | 0,63 | 0,83 |
| MobileNetV3-L | 0,65 | 0,75 |
| ResNet18 | 0,74 | 0,92 |

**Kích thước và tốc độ encoder:**

| Mô hình | Tham số | Encoder ONNX | CPU laptop, 1 luồng | Chrome trên laptop (WASM, 1 luồng) |
|---|---|---|---|---|
| MobileNetV3-S | 1,15 triệu | 3,7 MB | 1,3 ms | 6–26 ms |
| MobileNetV3-L | 3,34 triệu | 11,9 MB | 3,5 ms | — |
| ResNet18 | 11,37 triệu | 44,7 MB | 16,3 ms | 61–106 ms (p95 263 ms) |

Về chuyển đổi ONNX:
- Trên dữ liệu val thật, ONNX float32 cho **cùng cụm 100%** với PyTorch (lệch < 1e-5).
- Lượng tử hóa **INT8 tĩnh làm hỏng MobileNetV3** (chỉ 35% cùng cụm) mà không nhanh hơn, nên không dùng.
- Khi chạy trên web, cắt ảnh bằng canvas cho cùng cụm với Python ở 88% cửa sổ. Phần lệch là do video bị nén lại và thời điểm lấy khung khác nhau.

## Kiểm thử

```bash
node --test tests/*.test.mjs                    # 13 test: chớp mắt, nhắm mắt, mất mặt, cúi đầu, gục đầu, hiệu chỉnh, ngáp, CNN, cắt mặt
cd training && python -m pytest -q              # 34 test: dữ liệu, mô hình, gom cụm, ONNX, export
```

## Giới hạn

- YawDD **không có cảnh ngủ gật** và không có nhãn từng khung. Vì vậy phần buồn ngủ chỉ đo được số lần báo nhầm, chưa đo được recall. Cần tự quay thêm hoặc dùng NTHU-DDD.
- CNN chỉ học được nhóm **há miệng** và hai nhóm **đầu lệch nhẹ** (±6–9°). Nó chưa có nhóm nhắm mắt, nên nhắm mắt vẫn dựa vào landmark và blendshape.
- Ngưỡng thời gian (1,5 s, 2 s, PERCLOS 20%) lấy theo các bài báo. Chưa tối ưu trên dữ liệu có nhãn.
- PWA không chạy nền: tắt màn hình hoặc chuyển app khác thì camera dừng.
- Rung chỉ có trên Android.
- GitHub Pages không bật được cross-origin isolation nên ONNX Runtime chỉ chạy 1 luồng.
- Chưa đo FPS trên điện thoại thật: hãy dùng bảng Hiệu năng và xuất JSON.
