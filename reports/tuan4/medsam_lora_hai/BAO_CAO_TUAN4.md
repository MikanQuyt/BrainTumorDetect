# BÁO CÁO THỰC NGHIỆM TUẦN 4 — Nguyễn Thanh Hải (Dataset 3: BRISC 2025)

**Nhiệm vụ Tuần 4:**
1. Huấn luyện **`MedSAM-LoRA (r = 8, α = 16)`** trên **BRISC 2025**, đánh giá chi tiết theo từng nhóm bệnh (**Glioma**, **Meningioma**, **Pituitary**).
2. Thực hiện **Ablation Study chiến lược Prompt**: so sánh **`Box-only`** với **`Hybrid (Box + Peak Point)`** (kèm kiểm định độ bền vững khi hộp bị nhiễu `±15px`).

---

## 1. Cấu hình Huấn luyện & Kiểm định Dữ liệu BRISC 2025
- **Dữ liệu phân vùng (`has_mask = True, has_tumor = 1`):** `3.355` Train / `719` Validation / `719` Test (`210` Glioma, `245` Meningioma, `264` Pituitary).
- **Kiến trúc `MedSAM-LoRA`:** Đóng băng hoàn toàn `Image Encoder (ViT-B, 89.670.912 tham số)` và `Prompt Encoder`; chèn LoRA (`r = 8`, `α = 16.0`, `dropout = 0.05`, `294.912` tham số) vào `Query` và `Value` của 12 khối Attention; mở khóa toàn bộ `Mask Decoder` (`4.058.340` tham số) → tổng khả huấn **`4.353.252 / 94.030.384` (`4,63%`)**.
- **Hàm mất mát & tăng cường:** $L_{\text{Seg}} = 0.5\,L_{\text{Dice}} + 0.5\,L_{\text{Focal}}$ ($\gamma = 2.0, \alpha = 0.25$) + **`Box Jittering ±10px`** (hệ `1024×1024`). Huấn luyện 2 lượt độc lập (`prompt_mode = "box"` best epoch `5`, `val_dice = 93,37%`; `prompt_mode = "hybrid"` best epoch `6`, `val_dice = 93,23%`).
- **Peak Positive Point (chiến lược Hybrid):** Trích xuất tự động qua `extract_peak_points` dựa trên tương phản cường độ cục bộ so với vành nhu mô lân cận và bất đối xứng bán cầu bên trong vùng lõi hộp (`inner_margin = 0.10`), hoàn toàn không sử dụng `gt_mask` (`0%` rò rỉ dữ liệu).

---

## 2. Kết quả Ablation Chiến lược Prompt trên BRISC 2025 Test (`n = 719`)

### 2.1. Đối sánh trên Oracle Box (`0px` Jitter)
| Mô hình | Chiến lược Prompt | Box Jitter Eval | Số mẫu | Mask Dice Mean (%) | Mask Dice SD (%) | Mask Dice Median (%) | Mask IoU Mean (%) | HD95 Mean (px) | HD95 Median (px) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Zero-shot MedSAM (Baseline) | Box-only | 0px (Oracle Box) | 719 | 88.54 | 9.91 | 91.33 | 80.60 | 21.51 | 15.56 |
| **MedSAM-LoRA (r=8)** | **Box-only** | **0px (Oracle Box)** | **719** | **93.94** | **4.76** | **95.35** | **88.92** | **12.50** | **8.53** |
| **MedSAM-LoRA (r=8)** | **Hybrid (Box + Peak Point)** | **0px (Oracle Box)** | **719** | **93.91** | **4.79** | **95.20** | **88.86** | **12.60** | **8.54** |

- **Cải thiện `MedSAM-LoRA (Box)` so với Zero-shot Tuần 2:** `ΔMask Dice = +5.41%`, `ΔMask IoU = +8.32%`, `ΔHD95 = -9.01 px`.
- **So sánh `Hybrid (Box + Peak Point)` vs `Box-only` (Oracle Box):** `ΔDice = -0.03%` (Wilcoxon $p = 3.9781\times 10^{-5}$), `ΔHD95 = +0.10 px` ($p = 4.6182\times 10^{-3}$).

### 2.2. Kiểm định Độ bền vững khi Bounding Box bị Nhiễu (`Perturbed Box ±15px`)
| Mô hình | Chiến lược Prompt | Box Jitter Eval | Số mẫu | Mask Dice Mean (%) | Mask Dice SD (%) | Mask Dice Median (%) | Mask IoU Mean (%) | HD95 Mean (px) | HD95 Median (px) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| MedSAM-LoRA (r=8) | Box-only | ±15px | 719 | 93.03 | 5.35 | 94.38 | 87.39 | 14.19 | 10.00 |
| MedSAM-LoRA (r=8) | Hybrid (Box + Peak Point) | ±15px | 719 | 93.01 | 5.44 | 94.41 | 87.35 | 14.15 | 10.00 |

- **Chênh lệch khi Box nhiễu `±15px`:** `ΔDice = -0.03%` (Wilcoxon $p = 0.4165$, không có khác biệt có ý nghĩa thống kê), `ΔHD95 = -0.04 px`.

---

## 3. Đánh giá Chi tiết theo Từng Nhóm Bệnh (`Glioma`, `Meningioma`, `Pituitary`)
| Nhóm bệnh | Số mẫu | Zero-shot Mask Dice (%) | LoRA (Box) Mask Dice (%) | LoRA (Hybrid) Mask Dice (%) | ΔDice (Hybrid − Box) | LoRA (Box) Mask IoU (%) | LoRA (Hybrid) Mask IoU (%) | Zero-shot HD95 (px) | LoRA (Box) HD95 (px) | LoRA (Hybrid) HD95 (px) | ΔHD95 (Hybrid − Box) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Glioma** | 210 | 84.16 | **91.33** | 91.31 | -0.02 | 84.63 | 84.61 | 28.07 | **18.92** | 19.51 | +0.59 |
| **Meningioma** | 245 | 92.65 | 95.93 | **95.95** | +0.02 | 92.30 | **92.33** | 18.55 | 10.56 | **9.72** | **-0.84** |
| **Pituitary** | 264 | 88.20 | **94.18** | 94.08 | -0.10 | 89.19 | 89.01 | 19.04 | **9.21** | 9.80 | +0.59 |

### Nhận xét Khoa học
- **Cải thiện mạnh nhất ở nhóm khó (`Glioma`):** Ranh giới thâm nhiễm mờ khiến Zero-shot chỉ đạt `84.16%` Dice (`HD95 = 28.07 px`); sau tinh chỉnh `MedSAM-LoRA`, Dice tăng **`+7.17%`** lên `91.33%` và `HD95` giảm mạnh **`-9.15 px`**.
- **Nhóm `Meningioma` & `Pituitary`:** Đạt độ chính xác rất cao (`95.93–95.95%` và `94.18%` Dice; `HD95` giảm xuống dưới `10 px`).
- **Phân tích `Box` vs `Hybrid (Box + Peak Point)`:** Khi hộp đầu vào bám sát khối u (Oracle Box) và `MedSAM-LoRA` đã được huấn luyện với `Box Jittering ±10px`, tín hiệu hình học từ Box gần như bão hòa nên bổ sung `Peak Point` trích từ cường độ cục bộ cho kết quả gần tương đương `Box-only` (`ΔDice = -0.03%`). Tuy nhiên, `Hybrid` giúp giảm nhẹ sai số biên `HD95` trên `Meningioma` (`-0.84 px`) và khi hộp bị nhiễu `±15px` (`-0.04 px`), đồng thời `Box-only` đơn giản và ổn định nhất cho triển khai mặc định.

---

## 4. Biểu đồ & Minh họa Trực quan
- ![Đường cong huấn luyện](../../../image/tuan4/hai/fig1_medsam_lora_training_curves.png)
- ![So sánh theo 3 nhóm bệnh](../../../image/tuan4/hai/fig2_per_class_tumor_comparison.png)
- ![Ablation Box vs Hybrid](../../../image/tuan4/hai/fig3_prompt_ablation_box_vs_hybrid.png)
- ![So sánh định tính](../../../image/tuan4/hai/fig4_qualitative_box_vs_hybrid_grid.png)

## 5. Tài liệu & Dữ liệu Kiểm chứng
- Bảng số liệu: [overall_prompt_ablation.csv](overall_prompt_ablation.csv), [per_class_box_vs_hybrid.csv](per_class_box_vs_hybrid.csv), [perturbed_box_ablation.csv](perturbed_box_ablation.csv), [week4_hai_summary.json](week4_hai_summary.json), [per_sample_predictions.csv](per_sample_predictions.csv) (`3.595` dòng).
- Notebook tái lập: [Week4_MedSAM_LoRA_BRISC2025_Hai_Colab.ipynb](../../../notebooks/Week4_MedSAM_LoRA_BRISC2025_Hai_Colab.ipynb).
- Checkpoint (`box/best_medsam_lora.pt`, `hybrid/best_medsam_lora.pt`): lưu trữ nội bộ nhóm trên Google Drive (`Hai/BrainTumorDetect_Week4_Hai/`, không đưa lên Git).
