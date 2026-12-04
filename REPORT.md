# Phạm Ngọc Long · Lab N20

## 1. Bài toán và dữ liệu

- **Bài toán & Model:** Phát hiện đồ bảo hộ lao động (object detection, 12 lớp: `helmet`, `gloves`, `vest`, `boots`, `goggles`, `none`, `Person`, `no_helmet`, `no_goggle`, `no_gloves`, `no_boots`, `forklift`) với baseline là model nhỏ `yolo26n`.
- **Dữ liệu:** `construction-ppe` (nguồn Ultralytics, 1,000 ảnh công trường, license **CC BY 4.0**), chia sạch bằng `tools/prepare_data.py` theo tỷ lệ **600 train / 200 val / 200 test** (không trùng ảnh giữa các tập).
- **Metric:** Metric chính là `mAP50-95` trên tập `val`; metric phụ là `recall` (kèm `mAP50`, `precision`).
- **Người dùng & chi phí lỗi:** Dành cho bộ phận giám sát an toàn công trường. Lỗi **bỏ sót (False Negative)** — như không phát hiện công nhân thiếu mũ, kính hay giày bảo hộ — đắt giá hơn nhiều so với báo nhầm (False Positive), vì bỏ sót dẫn đến rủi ro tai nạn lao động trực tiếp.

## 2. Baseline

- **Cấu hình `base_s0`:** `yolo26n`, `epochs=30`, `imgsz=640`, `batch=16`, `seed=0`, `optimizer=AdamW`, `lr0=0.002` (LR đỉnh thực tế ~0.00185 ở epoch 3 theo đường cong `lr/pg0`), chạy trên **Google Colab Tesla T4 GPU**, thời gian **7.99 phút**.
- **Kết quả trên val (`runs/base_s0/eval_val.json`):** `mAP50-95 = 0.5167`, `mAP50 = 0.7395`, `precision = 0.8540`, `recall = 0.6765`.
- **Lệnh chạy lại:**
  ```bash
  python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
  python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
  ```

## 3. Chẩn đoán

![Đường cong huấn luyện base_s0](runs/base_s0/n20_curves.png)

![Dự đoán trên tập val của base_s0](figures/base_s0_val_pred.jpg)

- **Đọc đường cong (`runs/base_s0/n20_curves.png`):**
  - `train box loss` giảm đều từ ~1.70 xuống ~1.17 và `val box loss` giảm đều từ ~1.85 xuống ~1.10 đến hết epoch 30, chưa tăng ngược lại → **chưa bị overfit**.
  - `val mAP50-95` tăng nhanh đến khoảng epoch 17 (~0.48) rồi tăng chậm dần lên `0.5167` ở epoch 30, loss vẫn đang đi xuống → model **chưa hội tụ hoàn toàn**. Trong khi đó, `lr/pg0` tăng warmup lên ~0.00185 ở epoch 3 rồi giảm tuyến tính thẳng xuống gần 0 ở epoch 30, có thể làm tốc độ học giảm quá sớm.
- **Quan sát ảnh lỗi trên val (`figures/base_s0_val_pred.jpg`):**
  - Các vật thể lớn/rõ (`Person`, `helmet`, `boots`, `vest`) được nhận diện tốt với confidence cao (0.8–0.9).
  - Các vật thể nhỏ hoặc dễ nhầm như `goggles` (0.3), `no_goggle` (0.3), `gloves` (0.3–0.4), `no_gloves` (0.3–0.6), `no_boots` (0.4–0.5) có confidence thấp, đôi khi dự đoán chồng lấn cả `gloves` và `no_gloves` cạnh nhau.
- **Giả thuyết kiểm nghiệm ở bước sau:**
  1. **Lịch LR WSD (`--schedule wsd --decay 0.2`):** Giữ LR cao ổn định lâu hơn rồi mới giảm ở 20% cuối để model hội tụ sâu hơn thay vì bị linear decay làm chậm sớm.
  2. **Augmentation độ sáng (`hsv_v=0.6`):** Tăng biến thiên độ sáng để giúp phân biệt tốt hơn các vật thể nhỏ phụ thuộc ánh sáng/màu như `gloves`/`no_gloves`, `goggles`.
  3. **LP-FT (`--lpft 10 --freeze-layers 10`):** Đóng băng backbone 10 epoch đầu rồi mới mở khóa toàn bộ để giữ đặc trưng pretrained trên tập train nhỏ (600 ảnh).
  4. **Tăng độ phân giải (`imgsz=800`):** Giữ chi tiết tốt hơn cho các vật thể nhỏ (`goggles`, `gloves`, `no_goggle`).
  5. **Model lớn hơn (`model=yolo26s.pt`):** Kiểm tra giả thuyết `yolo26n` bị giới hạn dung lượng (underfit) với bài toán 12 lớp nhiều vật nhỏ.
  6. **Tắt mosaic sớm hơn (`close_mosaic=15`):** Cho model thêm thời gian học trên ảnh gốc không cắt ghép để giảm nhầm lẫn giữa các cặp lớp gần nhau.

## 4. Thí nghiệm

![So sánh mAP50-95 trên val giữa các cấu hình](runs/val_bars.png)

| Run | Thay đổi so với baseline | Giả thuyết kiểm | mAP50-95 (val) | Recall (val) | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| `base_s0` | — (baseline `yolo26n`, `imgsz=640`) | — | 0.5167 | 0.6765 | 7.99 | Mốc so sánh seed 0 |
| `wsd_s0` | `--schedule wsd --decay 0.2` | Giữ LR ổn định giúp hội tụ sâu hơn | 0.5200 | 0.6798 | 7.79 | Nhích nhẹ (+0.0033 mAP50-95) |
| `hsv_s0` | `hsv_v=0.6` | Biến thiên độ sáng giúp nhận diện PPE tốt hơn | 0.5128 | 0.6686 | 7.85 | Giảm nhẹ (-0.0039 mAP50-95) |
| `lpft_s0` | `--lpft 10 --freeze-layers 10` | Đóng băng backbone 10 epoch giữ đặc trưng pretrained | 0.4882 | 0.6212 | 7.81 | Giảm rõ (-0.0285), đóng băng làm backbone thích nghi kém |
| `imgsz800_s0` | `imgsz=800` | Tăng độ phân giải giúp bắt vật nhỏ (`goggles`, `gloves`) | 0.5405 | 0.6972 | 9.91 | Cải thiện rõ (+0.0238 mAP50-95, +0.0207 recall) |
| `y26s_s0` | `model=yolo26s.pt` | `yolo26n` thiếu dung lượng cho 12 lớp PPE | 0.5731 | 0.7318 | 10.30 | Tốt nhất (+0.0564 mAP50-95, +0.0553 recall) |
| `mosaic15_s0` | `close_mosaic=15` | Học ảnh nguyên bản lâu hơn giảm nhầm lớp | 0.5207 | 0.6709 | 7.91 | Nhích nhẹ (+0.0040 mAP50-95), recall giảm nhẹ |
| `base_s1` | Baseline với `seed=1` | Kiểm tra dao động theo seed của baseline | 0.5146 | 0.6746 | 7.94 | Ổn định so với `base_s0` |
| `y26s_s1` | `model=yolo26s.pt` với `seed=1` | Kiểm chứng độ ổn định của cấu hình thắng | 0.5736 | 0.7426 | 10.50 | Giữ vững mức tăng (+0.0590 so với `base_s1`) |

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: y26s

- **Metric chính (`mAP50-95` trên val, 2 seed ghép cặp `[0, 1]` — `runs/compare_base_vs_y26s_val_map50_95.json`):**
  - `seed 0`: `0.5731 - 0.5167 = +0.0565`
  - `seed 1`: `0.5736 - 0.5146 = +0.0590`
  - Trung bình `B - A`: **`+0.0577`**, khoảng `[min, max] = [+0.0565, +0.0590]` (không cắt 0, `p_signflip = 0.500`).
- **Metric phụ (`recall` trên val, 2 seed ghép cặp `[0, 1]` — `runs/compare_base_vs_y26s_val_recall.json`):**
  - `seed 0`: `0.7318 - 0.6765 = +0.0553`
  - `seed 1`: `0.7426 - 0.6746 = +0.0680`
  - Trung bình `B - A`: **`+0.0617`**, khoảng `[min, max] = [+0.0553, +0.0680]` (không cắt 0, `p_signflip = 0.500`).
- **Diễn giải trung thực:** `y26s` thắng `base` đồng đều trên cả 2 seed ở cả `mAP50-95` và `recall` (không đánh đổi recall để lấy precision), khoảng `[min, max]` dương và không cắt 0. Tuy nhiên với `n = 2` seed (`p` nhỏ nhất có thể là `0.5`), đây là bằng chứng nhất quán theo hướng tích cực chứ chưa phải kiểm định thống kê mạnh.

## 6. Ngưỡng

![Đường precision, recall và F1 theo ngưỡng của y26s_s0 trên val](runs/y26s_s0/threshold.png)

- **Quy tắc chọn:** Tối ưu **F1** trên tập `val` của `y26s_s0` (`tools/calibrate.py runs/y26s_s0`, lưu tại `runs/y26s_s0/threshold.json`).
- **Kết quả trên val:**
  - Ngưỡng chọn **`0.3403`**: `precision = 0.8746`, `recall = 0.7339`.
  - Ngưỡng mặc định thư viện **`0.2503`**: `precision = 0.8271`, `recall = 0.7540`.
- **Khuyến nghị cho người dùng ở mục 1:** Ngưỡng `0.3403` cân bằng F1 tốt nhất và giảm đáng kể cảnh báo giả (`+0.0475` precision so với mặc định). Nếu công trường yêu cầu khắt khe hơn về việc không bỏ sót lỗi bảo hộ, đội vận hành có thể hạ ngưỡng về `0.25` (hoặc calibrate theo `--rule recall --target ...`) tùy mức độ chịu tải cảnh báo giả.

## 7. Test (một lần)

- **Số lượt đo trên test (theo `runs/TEST_LOG.txt`):** **`1 lần`** (`2026-12-04 06:28:54  y26s_s0  threshold=0.3403`).
- **Kết quả trên tập `test` (`runs/y26s_s0/eval_test.json`, 200 ảnh, 12 lớp):**
  - `mAP50-95 = 0.5767`
  - `mAP50 = 0.7921`
  - `precision = 0.8687`
  - `recall = 0.7416`
- **So sánh với `val`:** Kết quả trên `test` (`mAP50-95 = 0.5767`, `P = 0.8687`, `R = 0.7416`) bám rất sát kết quả trên `val` của `y26s_s0` (`mAP50-95 = 0.5731`, `P = 0.8746`, `R = 0.7339` tại ngưỡng `0.3403`), cho thấy không bị overfit vào tập `val`.

## 8. Hạn chế và bước tiếp

- **Hạn chế:** Mới kiểm chứng ghép cặp trên **2 seed** (`s0, s1`) nên chưa tính được khoảng tin cậy bootstrap (cần từ 5 seed); mới chạy **30 epoch** ở `imgsz=640`; và thử từng yếu tố riêng lẻ nên chưa kiểm tra kết hợp `yolo26s` với `imgsz=800`.
- **Nếu có thêm 20 giờ GPU hoặc 500 ảnh có nhãn:**
  1. Thu thập/bổ sung thêm ảnh có nhãn cho các vật thể nhỏ và dễ nhầm (`goggles`, `no_goggle`, `gloves`, `no_gloves`) trong điều kiện thiếu sáng hoặc bị che khuất một phần.
  2. Chạy thử nghiệm kết hợp **`yolo26s` + `imgsz=800`** (và lịch `wsd` hoặc `epochs=50`) trên **5 seed ghép cặp** để có khoảng tin cậy 95% chắc chắn.
  3. Export model sang ONNX/TensorRT INT8 và đo `ms/ảnh` + `recall` trên phần cứng triển khai thực tế.

## 9. Cách chạy lại

- **Môi trường đã chạy:** Python `3.13.16`, PyTorch `2.14.1+cu130`, Ultralytics `8.4.226` trên Google Colab **Tesla T4 GPU**, sử dụng notebook [notebooks/n20_colab.ipynb](notebooks/n20_colab.ipynb).
- **Chuỗi lệnh đầy đủ từ repo sạch:**

```bash
pip install -r requirements.txt

# 1. Chuẩn bị dữ liệu
python tools/prepare_data.py --source construction-ppe

# 2. Baseline và 6 kỹ thuật trên seed 0
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
python tools/plots.py runs/base_s0

python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml

python tools/train.py --name hsv_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 hsv_v=0.6 seed=0
python tools/evaluate.py runs/hsv_s0 --data data/construction-ppe/data.yaml

python tools/train.py --name lpft_s0 --lpft 10 --freeze-layers 10 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/lpft_s0 --data data/construction-ppe/data.yaml

python tools/train.py --name imgsz800_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=800 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/imgsz800_s0 --data data/construction-ppe/data.yaml

python tools/train.py --name y26s_s0 data=data/construction-ppe/data.yaml model=yolo26s.pt epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/y26s_s0 --data data/construction-ppe/data.yaml

python tools/train.py --name mosaic15_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 close_mosaic=15 seed=0
python tools/evaluate.py runs/mosaic15_s0 --data data/construction-ppe/data.yaml

python tools/plots.py runs/base_s0 runs/wsd_s0 runs/hsv_s0 runs/lpft_s0 runs/imgsz800_s0 runs/y26s_s0 runs/mosaic15_s0 --bars --out runs/val_bars.png

# 3. Chứng minh trên seed 1, so sánh ghép cặp, chọn ngưỡng trên val và test 1 lần
python tools/train.py --name base_s1 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=1
python tools/evaluate.py runs/base_s1 --data data/construction-ppe/data.yaml

python tools/train.py --name y26s_s1 data=data/construction-ppe/data.yaml model=yolo26s.pt epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=1
python tools/evaluate.py runs/y26s_s1 --data data/construction-ppe/data.yaml

python tools/compare.py --a "runs/base_s*" --b "runs/y26s_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/y26s_s*" --metric recall
python tools/calibrate.py runs/y26s_s0
python tools/evaluate.py runs/y26s_s0 --data data/construction-ppe/data.yaml --split test --final
python verify.py
```
