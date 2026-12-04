# BÁO CÁO THỰC NGHIỆM TUẦN 4 — Lâm Gia Bảo (Dataset 4: BraTS2020)

**Nhiệm vụ Tuần 4:**
1. Huấn luyện và kiểm thử **`MedSAM-LoRA (r = 8, α = 16)`** trên **Dataset 4 (BraTS2020)** với lát cắt đa xung `[FLAIR, T1ce, T2]`.
2. Đo mức cải thiện chỉ số phân vùng **`Dice`** và sai số biên **`HD95`** trên cùng tập kiểm thử BraTS2020 so với mốc **MedSAM Zero-shot ở Tuần 2**.

---

## 1. Kiến trúc & Cấu hình Huấn luyện (`engine/train_medsam_lora_bao.py`)
- **Dữ liệu phân vùng BraTS2020 (`BraTS20_Training_XXX`, `has_tumor = 1, has_mask = True`):** `16.128` lát (`259` ca) Train / `3.313` lát (`55` ca) Validation / `3.373` lát (`55` ca) Test.
- **Kiến trúc `MedSamLoRA` (`models/medsam_lora.py`):** Đóng băng toàn bộ `Image Encoder (ViT-B, 89.670.912 tham số)` và `Prompt Encoder`; chèn LoRA (`r = 8`, `α = 16.0`, `dropout = 0.05`, `294.912` tham số) vào `Query` và `Value` của 12 khối Attention; mở khóa toàn bộ `Mask Decoder` (`4.058.340` tham số) → tổng khả huấn **`4.353.252 / 94.030.384` (`4,63%`)**, checkpoint nhẹ ~17 MB.
- **Hàm mất mát & tăng cường:** $L_{\text{Seg}} = 0.5\,L_{\text{Dice}} + 0.5\,L_{\text{Focal}}$ ($\gamma = 2.0, \alpha = 0.25$) + **`Box Jittering ±10px`** (hệ `1024×1024`).
- **Tối ưu hóa & tiết kiệm VRAM:** `AdamW` (`lr_lora = 1e-4`, `lr_decoder = 1e-4`, `weight_decay = 0.01`), `CosineAnnealingLR`, `AMP FP16`, `Gradient Checkpointing` trên 12 khối Transformer, `batch_size = 2`, `grad_accum = 8`, tự lưu `training_checkpoint.pt` sau mỗi epoch để resume trên Colab.
- **Giao thức đánh giá đối sánh công bằng:** Cả `MedSAM Zero-shot (Tuần 2)` và `MedSAM-LoRA (Tuần 4)` sử dụng cùng chuẩn hóa min-max `[0, 1]`, cùng phép nội suy logit `256×256 → 1024×1024` trước sigmoid (ngưỡng `0,5`) và cùng bộ mẫu tập `test` (`3.373` lát / `55` ca).

---

## 2. Đối sánh Dice & HD95: MedSAM Zero-shot (Tuần 2) vs MedSAM-LoRA (Tuần 4)

### 2.1. Mốc tham chiếu Tuần 2 (`reports/tuan2/week2/README.md`)
- Trên tập `val` BraTS2020 (`3.313` lát, `55` ca) ở Tuần 2: **MedSAM Zero-shot** đạt `Dice = 0,788` (TB lát) / `0,7822` (TB theo ca); `IoU = 0,678` (TB lát) / `0,6703` (TB theo ca).
- Vì Tuần 2 chưa đo `HD95` và chưa đánh giá trên tập `test`, pipeline Tuần 4 đo đồng thời cả **MedSAM Zero-shot** và **MedSAM-LoRA** trên cùng tập **`test` BraTS2020 (`55` ca / `3.373` lát)**, thực hiện suy luận thống kê chính ở mức **ca bệnh (`case_level`)** bằng **Bootstrap 95% CI (5.000 lần lấy mẫu lại theo ca)** và **kiểm định Wilcoxon ghép cặp theo ca**.

### 2.2. Kết quả trên Tập `test` BraTS2020 — Mức Ca bệnh (`n = 55` ca, suy luận chính)
*(Cập nhật từ `comparison_week2_vs_week4.csv` sau khi hoàn tất huấn luyện GPU trên Colab)*

| Phương pháp (Oracle Box) | Mask Dice TB ± SD | Mask IoU TB ± SD | HD95 ↓ (px @1024) | Win Rate (theo ca) |
|---|---:|---:|---:|---:|
| **MedSAM Zero-shot (Tuần 2)** | — | — | — | — |
| **MedSAM-LoRA (Tuần 4)** | — | — | — | — |
| **Cải thiện ($\Delta$, CI 95%, Wilcoxon $p$)** | — | — | — | — |

### 2.3. Kết quả trên Tập `test` BraTS2020 — Mức Lát cắt (`n = 3.373` lát)

| Phương pháp (Oracle Box) | Mask Dice TB ± SD | Mask IoU TB ± SD | HD95 ↓ (px @1024) |
|---|---:|---:|---:|
| **MedSAM Zero-shot (Tuần 2)** | — | — | — |
| **MedSAM-LoRA (Tuần 4)** | — | — | — |
| **Cải thiện ($\Delta$)** | — | — | — |

---

## 3. Lệnh Tái lập & Sản phẩm Đầu ra
```bash
# Kiểm thử đơn vị pipeline BraTS2020 Tuần 4
python -m unittest tests.test_bao_week4 tests.test_medsam_lora -v

# Huấn luyện MedSAM-LoRA trên BraTS2020 và tự động đối sánh với MedSAM Zero-shot (Tuần 2)
python -m engine.train_medsam_lora_bao \
    --ann dataset/brats2020_annotations.json \
    --medsam-ckpt checkpoints/medsam_vit_b.pth \
    --lora-r 8 --lora-alpha 16 --loss-mode focal --box-jitter 10 \
    --epochs 3 --batch-size 4 --grad-accum 4 --eval-batch-size 4 --amp \
    --eval-split test --out /content/drive/MyDrive/BrainTumorDetect/week4_medsam_lora_brats
```
- **Notebook Colab tái lập:** [Week4_MedSAM_LoRA_BraTS2020_Bao_Colab.ipynb](../../../notebooks/Week4_MedSAM_LoRA_BraTS2020_Bao_Colab.ipynb).
- **Đầu ra dự kiến sau khi chạy:** `BAO_CAO_TUAN4.md` (tự điền số liệu), `comparison_week2_vs_week4.csv/json`, `per_case_comparison.csv`, `per_image_comparison.csv`, `history.csv`, `training_curves.png`, `week4_dice_hd95_comparison.png`, `week4_qualitative_brats_grid.png`, và checkpoint `best_medsam_lora.pt` (~17 MB lưu nội bộ trên Google Drive nhóm).
