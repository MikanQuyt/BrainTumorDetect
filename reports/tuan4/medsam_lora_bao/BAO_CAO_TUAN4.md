# BÁO CÁO THỰC NGHIỆM TUẦN 4 — Lâm Gia Bảo (Dataset 4: BraTS2020)

**Nhiệm vụ Tuần 4:**
1. Huấn luyện và kiểm thử **`MedSAM-LoRA (r = 8, α = 16)`** trên **Dataset 4 (BraTS2020)** với lát cắt đa xung `[FLAIR, T1ce, T2]`.
2. Đo mức cải thiện chỉ số phân vùng **`Dice`** và sai số biên **`HD95`** trên cùng tập kiểm thử BraTS2020 so với mốc **MedSAM Zero-shot ở Tuần 2**.

---

## 1. Kiến trúc & Cấu hình Huấn luyện (`engine/train_medsam_lora_bao.py`)
- **Dữ liệu phân vùng BraTS2020 (`BraTS20_Training_XXX`, `has_tumor = 1, has_mask = True`):** `16.128` lát (`259` ca) Train / `3.313` lát (`55` ca) Validation / `3373` lát (`55` ca) Test.
- **Kiến trúc `MedSamLoRA` (`models/medsam_lora.py`):** Đóng băng `Image Encoder (ViT-B, 89.670.912 tham số)` và `Prompt Encoder`; chèn LoRA (`r = 8`, `α = 16.0`, `dropout = 0.05`, `294.912` tham số) vào `Query` và `Value` của 12 khối Attention; mở khóa `Mask Decoder` (`4.058.340` tham số) → tổng khả huấn **`4.353.252 / 94.030.384` (`4,63%`)**.
- **Hàm mất mát & tối ưu:** $L_{\text{Seg}} = 0.5\,L_{\text{Dice}} + 0.5\,L_{\text{Focal}}$ + **`Box Jittering ±10px`** (hệ `1024×1024`), `AdamW` (`lr = 0.0001`), `CosineAnnealingLR`, `AMP FP16`. Huấn luyện `2` epoch (tối ưu tại epoch `2`, `val_dice = 90.75%`, `val_iou = 84.02%`).
- **Giao thức đánh giá đối sánh công bằng:** Cả `MedSAM Zero-shot (Tuần 2)` và `MedSAM-LoRA (Tuần 4)` dùng chung chuẩn hóa min-max `[0, 1]`, nội suy logit `256×256 → 1024×1024` trước sigmoid (`threshold = 0.5`), và đánh giá ghép cặp trên đúng `55` ca (`3373` lát) tập `test`.

---

## 2. Đối sánh Dice & HD95: MedSAM Zero-shot (Tuần 2) vs MedSAM-LoRA (Tuần 4)

### 2.1. Mốc tham chiếu Tuần 2 (`reports/tuan2/week2/README.md`)
- Trên tập `val` BraTS2020 (`3.313` lát, `55` ca) ở Tuần 2: **MedSAM Zero-shot** đạt `Dice = 78.80%` (TB lát) / `78.22%` (TB theo ca); `IoU = 67.80%` (TB lát) / `67.03%` (TB theo ca).
- Vì Tuần 2 chưa đo `HD95` và chưa đánh giá trên tập `test`, bảng dưới đây đối chiếu trực tiếp hai mô hình trên cùng tập `test` (`55` ca / `3373` lát), với suy luận thống kê chính ở mức **ca bệnh (`case_level`)** bằng **Bootstrap 95% CI (`5000` lần theo ca)** và **kiểm định Wilcoxon ghép cặp theo ca**.

### 2.2. Kết quả trên Tập `test` BraTS2020 — Mức Ca bệnh (`n = 55` ca, suy luận chính)

| Phương pháp (Oracle Box) | Mask Dice TB ± SD | Mask IoU TB ± SD | HD95 ↓ (px @1024) | Win Rate (theo ca) |
|---|---:|---:|---:|---:|
| **MedSAM Zero-shot (Tuần 2)** | 76.64% ± 9.94% | 65.30% ± 11.65% | 39.99 ± 15.33 | — |
| **MedSAM-LoRA (Tuần 4)** | **89.46% ± 4.69%** | **82.09% ± 6.90%** | **21.28 ± 9.69** | **100.00% (Dice) / 98.18% (HD95)** |
| **Cải thiện ($\Delta$, CI 95%, Wilcoxon $p$)** | **+12.82%** (`[+11.21%, +14.70%]`, $p = 1.11e-10$) | **+16.79%** (`[+15.02%, +18.73%]`, $p = 1.11e-10$) | **-18.71 px** (`[-21.70, -15.99]`, $p = 1.17e-10$) | — |

### 2.3. Kết quả trên Tập `test` BraTS2020 — Mức Lát cắt (`n = 3373` lát)

| Phương pháp (Oracle Box) | Mask Dice TB ± SD | Mask IoU TB ± SD | HD95 ↓ (px @1024) |
|---|---:|---:|---:|
| **MedSAM Zero-shot (Tuần 2)** | 76.73% ± 18.77% | 65.38% ± 20.88% | 41.36 ± 25.16 |
| **MedSAM-LoRA (Tuần 4)** | **89.59% ± 9.73%** | **82.31% ± 13.41%** | **21.63 ± 19.26** |
| **Cải thiện ($\Delta$)** | **+12.86%** | **+16.93%** | **-19.73 px** |

---

## 3. Biểu đồ & Minh họa Trực quan
- ![Đường cong huấn luyện](../../../image/tuan4/bao/training_curves.png)
- ![Đối sánh Dice & HD95 theo ca bệnh](../../../image/tuan4/bao/week4_dice_hd95_comparison.png)
- ![So sánh định tính BraTS2020](../../../image/tuan4/bao/week4_qualitative_brats_grid.png)

## 4. Tài liệu & Dữ liệu Kiểm chứng
- Bảng số liệu: [comparison_week2_vs_week4.csv](comparison_week2_vs_week4.csv), [comparison_week2_vs_week4.json](comparison_week2_vs_week4.json), [per_case_comparison.csv](per_case_comparison.csv), [history.csv](history.csv).
- Notebook Colab tái lập: [Week4_MedSAM_LoRA_BraTS2020_Bao_Colab.ipynb](../../../notebooks/Week4_MedSAM_LoRA_BraTS2020_Bao_Colab.ipynb).
- Checkpoint (`best_medsam_lora.pt`, `latest_medsam_lora.pt`): lưu trữ nội bộ nhóm trên Google Drive (không đưa lên Git).
