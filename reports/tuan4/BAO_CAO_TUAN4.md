# 📋 BÁO CÁO TUẦN 4 — Lâm Gia Bảo

## Nhiệm vụ Tuần 4

1. **Huấn luyện và kiểm thử `MedSAM-LoRA` trên Dataset 4 (BraTS2020)**.
2. **Đo mức cải thiện chỉ số phân vùng `Dice` và sai số biên `HD95`** trên cùng tập kiểm thử BraTS2020 so với mốc **MedSAM Zero-shot ở Tuần 2**.

---

## 1. Kiến trúc MedSAM-LoRA (`models/medsam_lora.py`)

| Thành phần | Chi tiết |
|---|---|
| **Mô hình nền tảng** | `medsam_vit_b.pth` (SAM ViT-B 1024×1024 tiền huấn luyện trên 1.57M cặp ảnh–mask y khoa) |
| **Image Encoder PEFT** | Đóng băng toàn bộ 89.7M tham số gốc; tiêm `LoRAQkvLinear` (`r=8, α=16, dropout=0.1`) độc lập lên **Q** và **V** của cả 12 tầng `image_encoder.blocks[i].attn.qkv` |
| **Prompt Encoder** | Đóng băng 100% (giữ nguyên mã hóa hình học Box / Point trên lưới 64×64) |
| **Mask Decoder** | Chế độ mặc định `decoder_mode="full"` mở khóa tinh chỉnh toàn bộ `TwoWayTransformer` + `output_upscaling` (~4.06M tham số) để tinh chỉnh sắc nét đường biên khối u; hỗ trợ thêm chế độ `lora` và `frozen` |
| **Tiết kiệm VRAM** | Hỗ trợ `Gradient Checkpointing` trên 12 khối Transformer + `AMP FP16` + `Gradient Accumulation` |
| **Zero Latency Inference** | Hỗ trợ `merge_lora()` hợp nhất ma trận $\Delta W = \frac{\alpha}{r} B A$ trực tiếp vào trọng số `qkv` gốc |

### Thống kê Tham số (`r=8, α=16, decoder_mode="full"`)

| Nhóm thành phần | Số tham số | Trạng thái |
|---|---|---|
| Tổng tham số hệ thống | 94,030,384 | — |
| LoRA trên 12 tầng `image_encoder` (`Q, V`) | 294,912 (0.31%) | **Khả huấn** |
| `mask_decoder` | 4,058,340 (4.32%) | **Khả huấn** |
| **Tổng tham số khả huấn** | **4,353,252 (4.63%)** | **Lưu checkpoint ~17 MB** |

---

## 2. Cấu hình Huấn luyện (`engine/train_medsam_lora.py`)

| Siêu tham số | Giá trị |
|---|---|
| **Dataset** | BraTS2020 — các lát cắt có khối u (`has_tumor=1`, `has_mask=True`), ảnh 3 kênh `[FLAIR, T1ce, T2]`, đầu vào `1024×1024` chuẩn hóa min-max `[0, 1]` |
| **Hàm mất mát** | `BinaryDiceBCELoss` (`DiceLoss + BCEWithLogitsLoss`, tỷ lệ `1:1`) tính trên mask `1024×1024` |
| **Box Jittering** | Nhiễu ngẫu nhiên `±8%` kích thước hộp chuẩn khi train để tăng khả năng chống chịu với hộp tự sinh từ Nhánh 1 (`ViT-LoRA`) |
| **Optimizer & Scheduler** | `AdamW` (`lr_lora=1e-4`, `lr_decoder=1e-4`, `weight_decay=0.01`) + `CosineAnnealingLR` + `Gradient Clipping (1.0)` |
| **Tiết kiệm bộ nhớ** | `AMP FP16` + `Gradient Checkpointing` + `batch_size=2, grad_accum=8` (hỗ trợ chạy mượt trên cả RTX 4060 8GB và Colab T4 16GB) |
| **Resume & Early Stopping** | Lưu `training_checkpoint.pt` sau mỗi epoch, chọn `best_medsam_lora.pt` theo `val_dice` cao nhất |

---

## 3. Đối sánh Dice & HD95: MedSAM Zero-shot (Tuần 2) vs MedSAM-LoRA (Tuần 4)

### 3.1 Mốc Tuần 2 (`reports/tuan2/week2/README.md`)
Trên tập `val` BraTS2020 (3.313 lát, 55 ca) ở Tuần 2:
- **MedSAM Zero-shot (Tuần 2)**: `Dice = 0.788` (TB lát) / `0.7822` (TB theo ca); `IoU = 0.678` (TB lát) / `0.6703` (TB theo ca).
- Báo cáo Tuần 2 chưa đo `HD95` và chưa đo trên tập `test`, nên pipeline Tuần 4 (`engine/train_medsam_lora.py`) chạy lại đồng thời cả **MedSAM Zero-shot** và **MedSAM-LoRA** trên **cùng tập `test` của BraTS2020** với đầy đủ **Dice, IoU, HD95 (px @1024)**, khoảng tin cậy Bootstrap 95% và kiểm định Wilcoxon ghép cặp.

### 3.2 Kết quả Thực nghiệm trên Tập `test` BraTS2020
> *Điền số liệu sau khi chạy xong toàn tập trên GPU / Colab Notebook (`notebooks/Week4_MedSAM_LoRA_BraTS2020_Training.ipynb`) từ file `comparison_week2_vs_week4.csv`:*

| Phương pháp | Dice (TB ± SD) | IoU (TB ± SD) | HD95 ↓ (px @1024) | Win Rate (vs Zero-shot) |
|---|---|---|---|---|
| **MedSAM Zero-shot (Tuần 2)** | ___ | ___ | ___ | — |
| **MedSAM-LoRA (Tuần 4)** | ___ | ___ | ___ | ___ |
| **Mức cải thiện ($\Delta$)** | **+___** | **+___** | **-___ px** | **p = ___** |

---

## 4. Hướng dẫn Chạy & Tái lập

```bash
# 1. Chạy bộ kiểm thử tự động (Unit tests Tuần 1–4)
python -m unittest discover -s tests -v

# 2. Huấn luyện MedSAM-LoRA trên BraTS2020 và tự động so sánh Dice / HD95 với MedSAM Zero-shot
python -m engine.train_medsam_lora \
    --ann dataset/brats2020_annotations.json \
    --medsam-ckpt checkpoints/medsam_vit_b.pth \
    --lora-r 8 --lora-alpha 16 --decoder-mode full \
    --epochs 10 --batch-size 2 --grad-accum 8 --amp \
    --eval-split test --out runs/medsam_lora_brats

# 3. Hoặc chạy trực tiếp trên Google Colab với Notebook có sẵn tự động resume:
#    notebooks/Week4_MedSAM_LoRA_BraTS2020_Training.ipynb
```
