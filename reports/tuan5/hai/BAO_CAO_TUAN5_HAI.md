# BÁO CÁO THỰC NGHIỆM TUẦN 5 — Nguyễn Thanh Hải (`Nguyen_Thanh_Hai_tuan5`)

**Nội dung thực hiện:**
1. **Kiểm thử End-to-End** trên toàn bộ tập **Test BRISC 2025 (`n = 900`)** bằng `BrainTumorCascadedPipeline` (`ViT-LoRA` + `AutoPrompt/ViTDetBoxHead` + `MedSAM-LoRA` + `Morphological Postprocess`).
2. **False Positive Test** trên nhóm ảnh lành **`no_tumor`** của **BRISC 2025** và **BRAIN TUMOR DATASET: SEGMENTATION & CLASSIFICATION (`DS2: indk214`)**.

---

## 1. Cấu hình Pipeline & Tiền xử lý Kiểm thử
- `detection_threshold (τ)` = `0.35` | `prompt_mode` mặc định = `hybrid` | `box_padding` = `0.0`
- `use_skull_crop` = `False` | `use_clahe` = `False` (tắt xử lý lặp khi ảnh đầu vào đã qua chuẩn hóa Tuần 1)
- `use_fp16` = `True` | `enable_embedding_cache` = `True` | `postprocess` = `True`

---

## 2. Kết quả Kiểm thử End-to-End trên BRISC 2025 Test (`n = 900`: `719` có u, `181` không u)

### 2.1. Nhánh 1 — Phân loại Đa lớp & Sàng lọc Ngắt sớm (`Early Exit`)
- **Multiclass (4 lớp):** Test Accuracy = **`98.00%`**, Macro F1 = **`98.00%`**, Macro Recall = **`97.98%`**, Macro ROC-AUC = **`0.9993`**.
- **Sàng lọc Có u / Không u tại `τ = 0.35`:** Sensitivity (Recall) = **`99.58%`**, Specificity = **`98.34%`**, F1 = **`99.58%`** (`TP=716`, `TN=178`, `FP=3`, `FN=3`).

| Chế độ Prompt | Phạm vi đánh giá | Mean Box IoU (%) | Raw Dice (%) | Post Dice (%) | ΔDice Post | Post IoU (%) | Post HD95 (px) | Mean Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `hybrid` | All Tumor (`n=719`) | 71.58 | 79.22 | **78.73** | -0.49% | 70.64 | 21.55 | 299.9 |
| `hybrid` | Detected TP (`n=716`) | 71.88 | 79.55 | **79.06** | -0.49% | 70.93 | 21.55 | 370.0 |
| `box` | All Tumor (`n=719`) | 71.58 | 83.89 | **83.86** | -0.03% | 76.80 | 17.40 | 110.4 |
| `box` | Detected TP (`n=716`) | 71.88 | 84.24 | **84.21** | -0.03% | 77.12 | 17.40 | 132.8 |

### 2.2. Kết quả End-to-End theo Từng Nhóm Bệnh (`Glioma`, `Meningioma`, `Pituitary`)

| Chế độ Prompt | Nhóm bệnh | Số mẫu (`TP / Tổng`) | All-Slices Dice (%) | TP Post Dice (%) | TP Post IoU (%) | TP Post HD95 (px) |
|---|---|---:|---:|---:|---:|---:|
| `hybrid` | **Glioma** | 210 / 210 | 65.05 | 65.05 | 54.96 | 36.46 |
| `hybrid` | **Meningioma** | 242 / 245 | 84.10 | 85.15 | 78.92 | 17.38 |
| `hybrid` | **Pituitary** | 264 / 264 | 84.63 | 84.63 | 76.32 | 13.51 |
| `box` | **Glioma** | 210 / 210 | 69.04 | 69.04 | 59.39 | 34.02 |
| `box` | **Meningioma** | 242 / 245 | 90.31 | 91.43 | 86.66 | 10.93 |
| `box` | **Pituitary** | 264 / 264 | 89.65 | 89.65 | 82.47 | 10.10 |

---

## 3. Kiểm thử False Positive trên Ảnh `no_tumor` (BRISC 2025 & Indk214 DS2)

| Tập Dữ liệu | Ngưỡng `τ` | Tổng `no_tumor` | Ngắt sớm đúng (`TN`) | Specificity (%) | Báo giả (`FP`) | FPR (%) | Ca FP có Mask sau Hậu xử lý | Diện tích Mask giả TB (px / %) | Latency TB (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BRISC2025_Test | 0.35 | 181 | 178 | **98.34%** | 3 | **1.66%** | 3 | 3688.3 px (1.407%) | 27.8 |
| BRISC2025_Test | 0.50 | 181 | 178 | **98.34%** | 3 | **1.66%** | 3 | 3688.3 px (1.407%) | 27.8 |
| BRISC2025_Test | 0.65 | 181 | 179 | **98.90%** | 2 | **1.10%** | 2 | 3694.5 px (1.409%) | 26.0 |
| BRISC2025_Test | 0.80 | 181 | 180 | **99.45%** | 1 | **0.55%** | 1 | 5225.0 px (1.993%) | 24.1 |
| Indk214_DS2_Test | 0.35 | 282 | 273 | **96.81%** | 9 | **3.19%** | 9 | 627.7 px (0.885%) | 32.1 |
| Indk214_DS2_Test | 0.50 | 282 | 274 | **97.16%** | 8 | **2.84%** | 8 | 689.4 px (0.963%) | 30.7 |
| Indk214_DS2_Test | 0.65 | 282 | 274 | **97.16%** | 8 | **2.84%** | 8 | 689.4 px (0.963%) | 30.7 |
| Indk214_DS2_Test | 0.80 | 282 | 275 | **97.52%** | 7 | **2.48%** | 7 | 549.6 px (0.995%) | 29.4 |
| Indk214_DS2_All | 0.35 | 2000 | 1923 | **96.15%** | 77 | **3.85%** | 77 | 1145.1 px (1.096%) | 36.2 |
| Indk214_DS2_All | 0.50 | 2000 | 1945 | **97.25%** | 55 | **2.75%** | 55 | 1321.5 px (1.046%) | 32.2 |
| Indk214_DS2_All | 0.65 | 2000 | 1952 | **97.60%** | 48 | **2.40%** | 48 | 1306.0 px (1.022%) | 30.9 |
| Indk214_DS2_All | 0.80 | 2000 | 1970 | **98.50%** | 30 | **1.50%** | 30 | 593.8 px (0.859%) | 27.6 |

### 3.1. Đối chứng khi Tắt Cơ chế Ngắt sớm (`No Gate: τ = 0.0`)

| Tập Dữ liệu | Số mẫu kiểm định | Ca sinh Mask giả (>0px) | FPR không có Early Exit (%) | Diện tích Mask giả TB (px / %) | Latency TB (ms) |
|---|---:|---:|---:|---:|---:|
| BRISC2025_Test | 50 | 50 | **100.00%** | 1867.7 px (0.935%) | 388.8 |
| Indk214_DS2_Test | 50 | 50 | **100.00%** | 1116.1 px (1.029%) | 365.8 |
| Indk214_DS2_All | 50 | 50 | **100.00%** | 1117.4 px (0.933%) | 367.6 |

---

## 4. Biểu đồ & Minh họa Trực quan (`image/tuan5/hai/`)

### 4.1. Biểu đồ Tổng hợp Kết quả End-to-End & False Positive
![Tổng quan End-to-End BRISC 2025](../../../image/tuan5/hai/fig1_e2e_brisc2025_overview.png)

![So sánh chỉ số End-to-End theo từng nhóm bệnh](../../../image/tuan5/hai/fig2_e2e_per_class_metrics.png)

![Khảo sát False Positive theo ngưỡng τ trên ảnh No Tumor](../../../image/tuan5/hai/fig3_fp_notumor_threshold_sweep.png)

### 4.2. Ảnh Minh họa Suy luận End-to-End trên 4 Nhóm Ảnh BRISC 2025 Test
| No Tumor (Ngắt sớm Early Exit) | Glioma |
|---|---|
| ![No Tumor](../../../image/tuan5/hai/e2e_samples/e2e_no_tumor.png) | ![Glioma](../../../image/tuan5/hai/e2e_samples/e2e_glioma.png) |

| Meningioma | Pituitary |
|---|---|
| ![Meningioma](../../../image/tuan5/hai/e2e_samples/e2e_meningioma.png) | ![Pituitary](../../../image/tuan5/hai/e2e_samples/e2e_pituitary.png) |

### 4.3. Ví dụ Ca False Positive Điển hình trên Ảnh Lành (`no_tumor`)
| BRISC 2025 Test (`FP`) | Indk214 DS2 Test (`FP`) |
|---|---|
| ![FP BRISC2025](../../../image/tuan5/hai/fp_cases/fp_BRISC2025_Test_top1_brisc2025_train_02760_no_ax_t1.png) | ![FP DS2 Test](../../../image/tuan5/hai/fp_cases/fp_Indk214_DS2_Test_top1_testing_notumor_enh_Te-no_0228.png) |

---

## 5. Phân tích & Kết luận Thực nghiệm
1. **Hiệu quả sàng lọc hai nhánh trên toàn bộ BRISC 2025 Test (`n = 900`):**
   - Nhánh 1 (`ViT-LoRA`) đạt **Accuracy 4 lớp = `98.00%`** (`Macro ROC-AUC = 0.9993`), phát hiện đúng **`716 / 719` lát cắt có u (`Sensitivity = 99.58%`)** và ngắt sớm đúng **`178 / 181` ảnh lành (`Specificity = 98.34%`)** tại ngưỡng mặc định `τ = 0.35`.
2. **So sánh `Box` vs `Hybrid` trong suy luận End-to-End (dùng Box dự đoán từ `ViTDetBoxHead`):**
   - Với `Mean Box IoU = 71.58%` (`71.88%` trên tập TP), chiến lược **`box`** đạt hiệu năng End-to-End vượt trội hơn `hybrid`: **`Post Dice = 83.86%`** (TP: **`84.21%`**, `IoU = 77.12%`, `HD95 = 17.40 px`) và tốc độ nhanh hơn gần 2.7× (**`110.4 ms/ảnh`** so với **`299.9 ms/ảnh`**).
   - Theo từng nhóm bệnh (`box`, trên tập TP): **Meningioma** đạt **`91.43%` Dice** (`HD95 = 10.93 px`), **Pituitary** đạt **`89.65%` Dice** (`HD95 = 10.10 px`), còn **Glioma** đạt **`69.04%` Dice** (`HD95 = 34.02 px`) do ranh giới khối u thâm nhiễm không đồng nhất khiến Box dự đoán từ Nhánh 1 khó ôm trọn bằng Oracle Box Tuần 4.
3. **Kiểm thử False Positive trên ảnh `no_tumor` (BRISC 2025 + Indk214 DS2):**
   - Trên **`2.000` ảnh `no_tumor` của Indk214 DS2** (chưa từng thấy trong luồng train BRISC 2025), Early Exit giữ **`Specificity = 96.15%` (`FPR = 3.85%`)** tại `τ = 0.35`, cải thiện lên **`97.25%` (`FPR = 2.75%`)** tại `τ = 0.50` và **`98.50%` (`FPR = 1.50%`)** tại `τ = 0.80` với độ trễ chỉ **`27.6 – 36.2 ms/ảnh`**.
   - **Bằng chứng đối chứng tắt Early Exit (`No Gate: τ = 0.0`):** cả `50 / 50` ảnh lành ở mỗi tập đều bị MedSAM vẽ mặt nạ giả (**`FPR = 100.00%`**, diện tích mask giả trung bình `1116.1 – 1867.7 px`) và độ trễ tăng vọt lên **`365.8 – 388.8 ms/ảnh`** (~13× chậm hơn). Điều này khẳng định cơ chế **Early Exit** của Nhánh 1 đóng vai trò quyết định để chống báo giả và giữ tốc độ suy luận thực tế.

---

## 6. Tài nguyên & Mã nguồn Tái lập
- **Notebook Colab đã chạy đầy đủ trên T4 GPU:** [Week5_EndToEnd_FP_Test_BRISC2025_DS2_Hai_Colab.ipynb](../../../notebooks/Week5_EndToEnd_FP_Test_BRISC2025_DS2_Hai_Colab.ipynb)
- **Script đánh giá:** [eval_week5_hai.py](../../../engine/eval_week5_hai.py) | **Unit tests:** [test_week5_hai_eval.py](../../../tests/test_week5_hai_eval.py)
- **Bảng số liệu chi tiết:**
  - [e2e_brisc2025_per_class.csv](e2e_brisc2025_per_class.csv) | [e2e_brisc2025_per_sample.csv](e2e_brisc2025_per_sample.csv) | [e2e_brisc2025_summary.json](e2e_brisc2025_summary.json)
  - [fp_notumor_threshold_sweep.csv](fp_notumor_threshold_sweep.csv) | [fp_notumor_no_gate_baseline.csv](fp_notumor_no_gate_baseline.csv) | [fp_notumor_per_sample.csv](fp_notumor_per_sample.csv) | [fp_notumor_summary.json](fp_notumor_summary.json)
