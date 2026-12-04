# BÁO CÁO KỸ THUẬT TUẦN 5 — Hợp nhất Pipeline Hai Nhánh & Tối ưu Suy luận (`FP16` + `Image Embedding Caching`)

**Thành viên phụ trách:** Huỳnh Nguyễn Nhân Quyết

---

## 1. Kiến trúc Pipeline Hợp nhất (`models/cascaded_pipeline.py`)

Pipeline nối tiếp hai nhánh (`BrainTumorCascadedPipeline`) tích hợp trọn vẹn các mô-đun từ Tuần 1 đến Tuần 4 thành luồng suy luận end-to-end thống nhất:

1. **Tiền xử lý & Cắt hộp sọ (`data/skull_crop.py`):**
   - Cắt sát khung sọ theo 4 điểm cực trị đường bao lớn nhất (`skull_crop_box`) kèm cân bằng tương phản cục bộ `CLAHE`, lưu khung `crop_box = (x0, y0, x1, y1)` để ánh xạ ngược kết quả phân vùng về đúng hệ tọa độ ảnh MRI gốc `(H_orig, W_orig)`.
2. **Nhánh 1 — Phân loại `ViT-LoRA` & Ngắt sớm (`Early Exit`):**
   - Chạy `ViTLoRA` ở chế độ `torch.inference_mode()` + `FP16` tính xác suất có khối u `P(Tumor)` và dự đoán phân nhóm bệnh (`No Tumor`, `Glioma`, `Meningioma`, `Pituitary`).
   - **Ngắt sớm (`Early Exit`):** Khi `P(Tumor) < τ` (mặc định `τ = 0,35` ưu tiên độ nhạy sàng lọc khối u **`Tumor Recall > 95%`**), pipeline **dừng ngay lập tức** và trả về mặt nạ rỗng mà **không gọi** Auto-Prompt Generator, `MedSAM-LoRA` hay hậu xử lý.
   - **Tự sinh `Hybrid Prompt` khi có u:** Kết hợp hộp dự đoán từ `ViTDetBoxHead` (kèm tùy chọn `box_padding`, mặc định `0%`) với điểm cực đại dương `Peak Positive Point` (`extract_peak_points`), hoặc tự động chuyển sang Cơ chế 1 (`Attention Rollout + LayerCAM` + Lọc viền hộp sọ qua `AutoPromptGenerator`) cho mô hình không có nhánh hồi quy hộp.
3. **Nhánh 2 — Phân vùng `MedSAM-LoRA`:**
   - Nhận ảnh `1024×1024` (chuẩn hóa min-max `[0, 1]`) cùng `Hybrid Prompt` (`Box + Peak Point`) hoặc `Box-only` để xuất bản đồ xác suất và mặt nạ nhị phân.
4. **Hậu xử lý hình thái học (`utils/postprocess.py`):**
   - Chuỗi `Opening (elip 5×5)` → `Closing (elip 5×5)` → `Binary Fill Holes` → `Connected Component Filtering` (loại đốm nhiễu rời rạc ngoài khối u, lấp lỗ hoại tử nội khối u, giữ thành phần liên thông chính giao với vùng hộp prompt, có cơ chế bảo vệ khối u rất nhỏ không bị xói mòn mất).
   - Ánh xạ ngược mặt nạ nhị phân, bản đồ xác suất, hộp giới hạn và điểm prompt về đúng ảnh MRI gốc `(H_orig, W_orig)`.

---

## 2. Tối ưu hóa Suy luận

| Kỹ thuật tối ưu | Vị trí cài đặt | Cơ chế hoạt động |
|---|---|---|
| **FP16 Mixed Precision Inference** | `BrainTumorCascadedPipeline._autocast_ctx()` | Tự động kích hoạt `torch.amp.autocast("cuda", dtype=torch.float16)` trên GPU CUDA cho cả `ViT-LoRA` và `MedSAM-LoRA` (tự fallback `FP32` trên CPU), giảm VRAM và độ trễ tính toán. |
| **Image Embedding Caching (LRU)** | `ImageEmbeddingCache` + `MedSamLoRA.encode_image()` / `decode_with_embedding()` | Lưu bộ nhớ đệm LRU theo mã băm `SHA-256` ảnh cho `image_embeddings (1, 256, 64, 64)` (tùy chọn lưu GPU hoặc CPU). Khi thay đổi chiến lược prompt (`Box` ↔ `Hybrid`), điều chỉnh hộp/điểm (`resegment_with_prompt`) hoặc ngưỡng mask trên cùng ảnh MRI, pipeline bỏ qua hoàn toàn `Image Encoder (89,7M tham số)` và chỉ chạy lại `Mask Decoder`. |
| **Zero-overhead LoRA Merge** | `LoRAQKV.merge_lora()` / `MedSamLoRA.merge_lora_for_inference()` | Tùy chọn hợp nhất trực tiếp $\Delta W = \frac{\alpha}{r} B A$ vào trọng số `qkv` gốc khi triển khai suy luận (`--merge-lora`). |
| **Early Exit (`No Tumor`)** | `BrainTumorCascadedPipeline.predict()` | Ngắt nhánh sau `ViT-LoRA` đối với các lát cắt không có u, loại bỏ hoàn toàn chi phí `MedSAM-LoRA` trên nhóm lát cắt lành. |

---

## 3. Lệnh Chạy & Kiểm định trên Google Colab

```bash
# 1. Chạy kiểm thử đơn vị pipeline Tuần 5
python -m unittest tests.test_cascaded_pipeline -v

# 2. Chạy suy luận End-to-End & Benchmark (FP32 vs FP16 vs Early Exit vs Embedding Cache) trên Colab
python -m engine.infer_pipeline \
    --vit-ckpt /content/drive/MyDrive/BrainTumorDetect/checkpoints/best_lora.pt \
    --medsam-ckpt /content/BrainTumorDetect/checkpoints/medsam_vit_b.pth \
    --medsam-lora-ckpt /content/drive/MyDrive/BrainTumorDetect/checkpoints/best_medsam_lora.pt \
    --ann dataset/ds3_annotations.json --split test --limit 100 --benchmark \
    --out /content/drive/MyDrive/BrainTumorDetect/week5_pipeline/benchmark
```

- **Notebook Colab tái lập:** [Week5_EndToEnd_Cascaded_Pipeline_Colab.ipynb](../../notebooks/Week5_EndToEnd_Cascaded_Pipeline_Colab.ipynb).
- **Kiểm thử tự động:** [test_cascaded_pipeline.py](../../tests/test_cascaded_pipeline.py) kiểm định hậu xử lý hình thái học, ánh xạ ngược tọa độ, ngắt sớm `No Tumor` (`0` lượt gọi Image Encoder), `ImageEmbeddingCache` (hit/miss/LRU eviction), hợp nhất trọng số `merge_lora_for_inference()` và luồng benchmark.
