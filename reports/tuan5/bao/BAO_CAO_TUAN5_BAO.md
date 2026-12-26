# BÁO CÁO THỰC NGHIỆM TUẦN 5 — Lâm Gia Bảo (Dataset 4: BraTS2020)

**Nhiệm vụ Tuần 5:**
1. **Kiểm thử End-to-End** toàn diện hệ thống hai nhánh nối tiếp (`ViT-LoRA` + `ViTDetBoxHead` + `Early Exit` → `MedSAM-LoRA` → `Morphological Postprocess`) trên toàn bộ tập **Test của BraTS2020 (`6,175` lát cắt = `3,373` có u + `2,802` không u, `55` ca bệnh)**.
2. **Hardware Profiling ở chế độ FP16**: Đo lường chính xác **VRAM (`Static` & `Peak Allocated/Reserved`)**, **Số lượng tham số & Dung lượng lưu trữ**, và **Độ trễ `ms/slice` (kèm phân rã từng công đoạn & thời gian quét trọn khối 3D `155` lát/ca)**.

---

## 1. Cấu hình Pipeline Hợp nhất End-to-End trên BraTS2020
- **Tiền xử lý:** `use_skull_crop = False`, `use_clahe = False` (lát cắt BraTS2020 đã bóc tách hộp sọ và chuẩn hóa Z-score đa xung `[FLAIR, T1ce, T2]` từ Tuần 1).
- **Nhánh 1 (`ViT-LoRA r=8` + `ViTDetBoxHead`):** Ngưỡng sàng lọc `τ = 0.35` kích hoạt **Ngắt sớm (`Early Exit`)** cho lát cắt không u; tự động dự đoán hộp giới hạn chuẩn hóa khi phát hiện có u (`prompt_mode = "box"`, `box_padding = 0.0`, đồng nhất với chiến lược huấn luyện `Box Jittering ±10px` ở Tuần 4).
- **Nhánh 2 (`MedSAM-LoRA r=8` + Hậu xử lý hình thái học):** Suy luận `FP16` + hợp nhất trọng số `merge_lora_for_inference()` (Zero-overhead LoRA), hậu xử lý `Opening(3×3) -> Closing(5×5) -> Binary Fill Holes -> Multi-lobe Component Filtering`.

---

## 2. Kết quả Kiểm thử End-to-End trên Tập Test BraTS2020 (`6,175` lát / `55` ca)

### 2.1. Nhánh 1 — Hiệu quả Sàng lọc Khối u, Ngắt sớm (`Early Exit`) & Định vị Hộp Tự động
- **Phân loại Sàng lọc (`τ = 0.35`, `n = 6,175` lát):**
  - **Accuracy:** **`95.61%`** | **Sensitivity (Recall):** **`94.40%`** | **Specificity:** **`97.07%`** | **Precision:** **`97.49%`** | **F1-Score:** **`95.92%`** | **ROC-AUC:** **`0.9911`**.
  - **Ma trận nhầm lẫn:** `TP = 3,184`, `TN = 2,720`, `FP = 82`, `FN = 189`.
  - **Hiệu quả Ngắt sớm (`Early Exit`):** Loại bỏ sớm **`2,909 / 6,175` lát (`47.11%` toàn tập)** ngay sau Nhánh 1 mà không cần gọi `MedSAM-LoRA`; trên `2,802` lát não lành, pipeline ngắt sớm chính xác **`2,720` lát (`97.07%`)**.
- **Định vị Khối u Tự động (`ViTDetBoxHead` vs `GT Box`):**
  - Trên các lát phát hiện đúng (`Detected TP, n = 3,184`): **Mean Box IoU = `72.98% ± 18.35%`** (Median `78.20%`), **`IoU@0.50 = 88.51%`**, **`IoU@0.75 = 58.89%`**.
  - Trên toàn bộ lát có u (`All Tumor, n = 3,373`, tính cả `FN = 0`): **Mean Box IoU = `68.89%`**, **`IoU@0.50 = 83.55%`**.

### 2.2. Nhánh 2 — Chất lượng Phân vùng End-to-End & Đối sánh Xuyên suốt Tuần 2 → Tuần 4 → Tuần 5

| Hệ thống & Giao thức Lời nhắc | Cần Bác sĩ Vẽ Hộp? | Case Dice (%) | Case IoU (%) | Case HD95 ↓ (`px @1024`) | Case HD95 ↓ (`mm @240px`) | Slice Dice (%) |
|---|:---:|---:|---:|---:|---:|---:|
| **Tuần 2: MedSAM Zero-shot + Oracle GT Box** | Có (Thủ công) | `76.64%` | `65.30%` | `39.99` | — | `76.73%` |
| **Tuần 4: MedSAM-LoRA + Oracle GT Box (Upper-bound)** | Có (Thủ công) | `89.46%` | `82.09%` | `21.28` | — | `89.59%` |
| **Tuần 5: End-to-End (`Detected TP`, `n = 3,184` lát / `55` ca)** | **Không (Tự động 100%)** | **`84.16% ± 9.31%`** | **`75.46%`** | **`44.12`** | **`10.00 mm`** | **`84.70%`** |
| **Tuần 5: End-to-End (`All Tumor + phạt FN`, `n = 3,373` lát / `55` ca)** | **Không (Tự động 100%)** | **`79.80%`** (`CI95 [76.48%, 82.69%]`) | **`71.63%`** | **`44.12`** | **`10.06 mm`** | **`79.95%`** |

> **Nhận xét trọng tâm:** Ngay cả khi vận hành **tự động hoàn toàn 100% không cần bác sĩ khoanh hộp chuẩn**, hệ thống End-to-End Tuần 5 vẫn **vượt xa `MedSAM Zero-shot + Oracle GT Box` của Tuần 2** (`+7.52%` Case Dice trên nhóm TP và `+3.16%` trên toàn bộ lát u tính cả phạt sót), đồng thời giữ khoảng cách định vị (`Localization Gap`) rất nhỏ so với mức trần lý thuyết Oracle Box của Tuần 4.

### 2.3. Ablation Chiến lược Lời nhắc Tự sinh (`Box` vs `Hybrid` & `Box Padding`)

| Chế độ Prompt | `box_padding` | Raw Dice (%) | Postprocess Dice (%) | Postprocess IoU (%) | Postprocess HD95 (`px @1024`) |
|---|---:|---:|---:|---:|---:|
| `box` | `0.00` | `80.72%` | **`80.58%`** | `72.04%` | `53.91` |
| `box` | `0.05` | `80.95%` | **`80.84%`** | `72.35%` | `53.34` |
| `box` | `0.08` | `80.98%` | **`80.87%`** | `72.37%` | `53.33` |
| `hybrid` | `0.00` | `72.55%` | **`72.13%`** | `61.82%` | `69.61` |
| `hybrid` | `0.05` | `73.03%` | **`72.69%`** | `62.28%` | `68.16` |
| `hybrid` | `0.08` | `72.84%` | **`72.46%`** | `62.00%` | `69.27` |

---

## 3. Hardware Profiling Chế độ FP16 (`NVIDIA GeForce RTX 4060 Laptop GPU`, `8188 MB VRAM`)

### 3.1. Thống kê Tham số & Dung lượng Lưu trữ Mô hình

| Thành phần Kiến trúc | Tổng Tham số | Tham số Khả huấn (`%`) | Trọng số FP32 (MB) | Trọng số FP16 (MB) | Dung lượng Checkpoint LoRA (MB) |
|---|---:|---:|---:|---:|---:|
| **Stage 1: ViT-LoRA (r=8) + ViTDetBoxHead** | `86,597,319` | `798,663` (`0.92%`) | `330.3` | `165.2` | `3.07` |
| **Stage 2: MedSAM-LoRA (r=8) + MaskDecoder** | `94,030,384` | `4,353,252` (`4.63%`) | `358.7` | `179.3` | `16.66` |
| **Full End-to-End Pipeline (Unmerged)** | `180,627,703` | `5,151,915` (`2.85%`) | `689.0` | `344.5` | `19.73` |
| **Full End-to-End Pipeline (Merged LoRA Inference)** | `180,332,791` | `0` (`0.00%`) | `687.9` | `344.0` | `19.73` |

### 3.2. Độ trễ (`ms/slice`), Thông lượng (`FPS`), Thời gian Quét Khối 3D (`155 lát/ca`) & Tiêu thụ VRAM

| Cấu hình Suy luận | Độ chính xác | Mean ± SD (`ms/slice`) | Median (`ms`) | P95 (`ms`) | FPS | Quét 1 Ca 3D (`155` lát) | Tăng tốc vs FP32 | Static VRAM (MB) | Peak Allocated VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. FP32 Baseline (Tumor, Unmerged)** | `FP32` | `399.18 ± 36.10` | `387.55` | `447.98` | `2.5` | `61.87s` | **`1.00×`** | `698` | **`3101`** |
| **2. AMP FP16 (Tumor, Unmerged LoRA)** | `AMP FP16` | `321.71 ± 98.01` | `280.88` | `564.97` | `3.1` | `49.87s` | **`1.24×`** | `698` | **`1919`** |
| **3. AMP FP16 + Merged LoRA (Tumor)** | `AMP FP16` | `351.38 ± 109.42` | `300.90` | `548.77` | `2.9` | `54.46s` | **`1.14×`** | `698` | **`1919`** |
| **4. Pure FP16 Weights (.half() + Merged, Tumor)** | `FP16 Weights` | `342.88 ± 113.91` | `279.39` | `544.79` | `2.9` | `53.15s` | **`1.16×`** | `381` | **`1595`** |
| **5. FP16 Clinical Mix (Tumor + Early Exit)** | `AMP FP16` | `212.53 ± 169.50` | `254.60` | `515.85` | `4.7` | `32.94s` | **`1.88×`** | `698` | **`1919`** |
| **6. FP16 Early Exit Only (No Tumor Slice)** | `AMP FP16` | `44.55 ± 23.42` | `36.88` | `93.93` | `22.4` | `6.90s` | **`8.96×`** | `698` | **`698`** |
| **7. FP16 + Embedding Cache Hit (Re-prompt)** | `AMP FP16` | `197.03 ± 108.80` | `154.20` | `401.81` | `5.1` | `30.54s` | **`2.03×`** | `698` | **`1919`** |

- **Kiểm chứng Bảo toàn Độ chính xác Số học `FP16` vs `FP32`:** Độ lệch tuyệt đối trung bình `|Dice_FP16 - Dice_FP32| = 0.000845` (tối đa `0.021565`) → **không suy giảm chất lượng phân vùng**, trong khi chế độ `Pure FP16 (.half() + Merged LoRA)` tiết kiệm **`48.56%` Peak VRAM** so với `FP32`.

### 3.3. Phân rã Độ trễ Từng Công đoạn ở Chế độ FP16 (`ms/slice`)

| Công đoạn Pipeline | Lát có u Mean (`ms`) | Lát có u P95 (`ms`) | Tỷ trọng Lát có u (`%`) | Lát không u Early Exit (`ms`) | Tỷ trọng Early Exit (`%`) |
|---|---:|---:|---:|---:|---:|
| `preprocess` | `2.84` | `5.93` | `0.8%` | `2.71` | `6.1%` |
| `stage1_classify` | `50.09` | `111.14` | `14.3%` | `41.33` | `92.8%` |
| `prompt_gen` | `0.36` | `0.70` | `0.1%` | `0.00` | `0.0%` |
| `stage2_encode` | `161.75` | `193.27` | `46.0%` | `0.00` | `0.0%` |
| `stage2_decode` | `23.62` | `59.05` | `6.7%` | `0.00` | `0.0%` |
| `postprocess` | `82.19` | `177.39` | `23.4%` | `0.00` | `0.0%` |
| `total` | `351.38` | `548.77` | `100.0%` | `44.55` | `100.0%` |

---

## 4. Biểu đồ & Minh họa Trực quan (`image/tuan5/bao/`)
- ![Tổng quan kết quả End-to-End BraTS2020](../../../image/tuan5/bao/fig1_e2e_brats2020_overview.png)
- ![Hardware Profiling chế độ FP16](../../../image/tuan5/bao/fig2_fp16_hardware_profiling.png)
- ![Đường cong đánh đổi ngưỡng sàng lọc τ](../../../image/tuan5/bao/fig3_threshold_tradeoff_curve.png)
- ![Minh họa trực quan 5 bước End-to-End](../../../image/tuan5/bao/fig4_e2e_qualitative_grid.png)

## 5. Danh mục Sản phẩm Kiểm chứng & Tái lập
- Số liệu End-to-End: [e2e_brats2020_summary.json](e2e_brats2020_summary.json), [e2e_brats2020_per_case.csv](e2e_brats2020_per_case.csv), [e2e_brats2020_per_sample.csv](e2e_brats2020_per_sample.csv), [e2e_threshold_sweep.csv](e2e_threshold_sweep.csv), [e2e_prompt_ablation.csv](e2e_prompt_ablation.csv).
- Số liệu Hardware Profiling: [hardware_profiling.csv](hardware_profiling.csv), [hardware_profiling.json](hardware_profiling.json), [parameter_profile.csv](parameter_profile.csv), [stage_breakdown_fp16.csv](stage_breakdown_fp16.csv).
- Notebook Colab tái lập: [Week5_EndToEnd_Profiling_BraTS2020_Bao_Colab.ipynb](../../../notebooks/Week5_EndToEnd_Profiling_BraTS2020_Bao_Colab.ipynb).
