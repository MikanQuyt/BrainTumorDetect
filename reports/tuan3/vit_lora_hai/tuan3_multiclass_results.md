# Báo cáo Huấn luyện & Đánh giá Tuần 3 — ViT-LoRA + ViTDetBoxHead + MedSAM (Multiclass)

## 1. Cấu hình Huấn luyện
- **Tác vụ & Dữ liệu:** Phân loại đa lớp khối u não (`multiclass`, 4 lớp) trên bộ dữ liệu BRISC 2025 (`train=4200`, `val=900`, `test=900`).
- **Kiến trúc:** `google/vit-base-patch16-224-in21k` + LoRA (`r=8`, `alpha=16`, 800,201 / 86,598,857 tham số khả huấn = `0.92%`) + `ViTDetBoxHead`.
- **Siêu tham số:** `loss=focal`, `box_loss_weight=1.0`, `batch_size=32`, `lr_lora=3e-4`, `scheduler=plateau`, `early_stop_metric=loss` (`patience=30`).
- **Hội tụ:** Dừng sớm (Early Stopping) tại **Epoch 226**, trọng số tốt nhất theo `tuan3_multiclass_test_metrics.json` là **Epoch 166** (`test_loss = 0.2847`: `cls_loss = 0.0276`, `box_loss = 0.2571`).  
  *(Ghi chú kiểm toán: tệp `tuan3_multiclass_history.csv` chỉ còn lưu 35 dòng cuối từ Epoch 192 đến 226 do lịch sử các epoch trước bị ghi đè khi chạy `--resume`; báo cáo trước đó ghi nhầm mốc dừng/lưu phụ Epoch 196 / `loss = 0.3557` nay đã đối chiếu chuẩn về đúng JSON gốc).*

## 2. Kết quả Phân loại & Sàng lọc trên tập Test (900 ảnh)
| Nhiệm vụ | Chỉ số | Kết quả |
| :--- | :--- | :--- |
| **Phân loại đa lớp (Multiclass)** | Test Accuracy | **98.11%** (`0.9811`) |
| **Phân loại đa lớp (Multiclass)** | Macro F1-Score (4 lớp) | **98.10%** (`0.9810`) |
| **Phân loại đa lớp (Multiclass)** | Macro Recall (4 lớp) | **98.08%** (`0.9808`) |
| **Phân loại đa lớp (Multiclass)** | Macro ROC-AUC (OvR, 4 lớp) | **0.9994** |
| **Sàng lọc nhị phân ($\tau = 0.35$)** | Tumor Recall / Sensitivity (Có u vs. Không u) | **99.58%** |
| **Sàng lọc nhị phân ($\tau = 0.35$)** | Specificity (Độ đặc hiệu lớp Không u) | **98.34%** |
| **Sàng lọc nhị phân ($\tau = 0.35$)** | Tumor F1-Score (Nhị phân lớp Có u) | **99.58%** |

## 3. Kết quả Định vị Auto-Prompt & Phân đoạn Zero-shot MedSAM
- **Toàn tập Test có u (`n = 719` ảnh, `ViTDetBoxHead`):** `Mean Box IoU = 71.90% ± 21.79%`, `Median = 78.55%`, `Box IoU@50 = 85.67%`, `Box IoU@75 = 56.75%`.
- **Đối sánh trên tập con `100` mẫu Test có u (Heatmap vs `ViTDetBoxHead` → Zero-shot MedSAM):**
| Nhóm chỉ số | Phương pháp sinh Prompt | Mean ± SD | Median | Ghi chú |
| :--- | :--- | :--- | :--- | :--- |
| **Box IoU (Định vị Hộp)** | Weakly-supervised Heatmap | 30.73% ± 27.03% | 23.79% | `Box IoU@50 = 29.0%`, `Pointing Acc = 84.0%` |
| **Box IoU (Định vị Hộp)** | **ViTDetBoxHead (Supervised)** | **68.01% ± 21.24%** | **75.19%** | **`Box IoU@50 = 84.0%`**, **`Box IoU@75 = 51.0%`** |
| **MedSAM Mask Dice** | Heatmap Prompt | 46.22% ± 37.66% | 49.94% | `n_pred_empty = 0` |
| **MedSAM Mask Dice** | **ViTDetBoxHead Prompt** | **82.13% ± 21.54%** | **89.75%** | **Tăng +35.91% Mask Dice** |
| **MedSAM Mask IoU** | Heatmap Prompt | 38.32% ± 34.51% | 33.29% | — |
| **MedSAM Mask IoU** | **ViTDetBoxHead Prompt** | **73.79% ± 23.11%** | **81.41%** | **Tăng +35.47% Mask IoU** |
| **MedSAM HD95 (px)** | Heatmap Prompt | 166.52 ± 145.30 | 122.15 | — |
| **MedSAM HD95 (px)** | **ViTDetBoxHead Prompt** | **38.53 ± 49.24** | **21.59** | **Giảm 4.3 lần sai số biên** |

## 4. Ghi chú Phạm vi Hoàn thành & Kiểm toán Tuần 3
- **Bài toán phân loại Nhị phân (BRISC 2025):** Đã chạy kiểm chứng trên Colab (`Acc = 97.22%`, `F1 = 98.24%`, `Sensitivity @ τ=0.35 = 99.86%` theo `fileCheck/Hai/checkHai_tuan3.md`) nhưng tệp `test_metrics.json` nhị phân chưa được lưu riêng vào thư mục `reports/tuan3/vit_lora_hai/`.
- **Ablation Study số 1 (Khảo sát hạng LoRA $r \in \{4, 8, 16, 32\}$ so với Full Fine-tuning):** Số lượng tham số khả huấn theo từng hạng đã được tổng hợp đầy đủ tại [week3_hnnq_metrics.json](../vit_lora_auto_prompt/week3_hnnq_metrics.json), còn chuỗi huấn luyện đầy đủ đa cấu hình trên GPU Colab (`PENDING_COLAB_GPU`) được đóng gói sẵn tại [Week3_ViT_LoRA_BRISC2025_Ablation_Colab.ipynb](../../../notebooks/Week3_ViT_LoRA_BRISC2025_Ablation_Colab.ipynb) và [run_lora_rank_ablation.py](../../../experiments/run_lora_rank_ablation.py).
- **Vị trí lưu trữ Checkpoint:** Trọng số nhẹ đã có sẵn bản cục bộ tại `checkpoints/tuan3/hai/multiclass/` (`best_lora.pt`, `loss_best.pth`) và đồng bộ dự phòng trên Google Drive nhóm (không đưa lên Git).
