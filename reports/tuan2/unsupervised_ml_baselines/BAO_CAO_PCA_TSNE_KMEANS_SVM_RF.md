# Báo cáo Phân tích Không Giám sát (`PCA`, `t-SNE`, `K-Means`) & Đối sánh Học máy Cổ điển (`PCA + SVM / Random Forest`) với `ViT` và `ViT-LoRA`

## 1. Thiết kế Đặc trưng Ảnh MRI & Quy trình Chống Rò rỉ Dữ liệu
- **Chế độ biểu diễn đầu vào (`feature_mode = radiomic`):** Mỗi lát cắt MRI sau tiền xử lý cắt hộp sọ (`Skull Cropping`) và cân bằng tương phản cục bộ (`CLAHE`) được trích xuất thành vector **`682` đặc trưng bức xạ - hình thái học**, bao gồm:
  1. Lưới cường độ không gian `24×24` (`576` chiều) nắm bắt cấu trúc giải phẫu tổng thể.
  2. Thống kê mô-men bậc cao (`Mean, Std, Skewness, Kurtosis, Entropy`), phân vị cường độ và phân bố theo 4 góc phần tư, vùng lõi nhu mô, vành màng não ngoại vi và vùng hố yên (`32` chiều).
  3. Đặc trưng **bất đối xứng hai bán cầu não trái – phải** (`16` chiều) — dấu hiệu thần kinh học quan trọng khi khối u làm biến dạng đường giữa hoặc tăng tín hiệu khu trú một bên.
  4. Histogram hướng gradient `Sobel` (`HOG 2×2×8`), năng lượng biên và độ sắc nét bậc hai `Laplacian` (`52` chiều) cùng chênh lệch liên kênh đa xung `[FLAIR, T1ce, T2]` (`6` chiều).
- **Nguyên tắc không rò rỉ dữ liệu (`Zero Data Leakage`):** Bộ chuẩn hóa `StandardScaler` và phép chiếu `PCA` luôn được khớp (`fit`) **chỉ trên tập `Train`** (hoặc `Inner-Train` trong từng Fold của `5-Fold CV`), sau đó mới chiếu (`transform`) sang tập `Validation` và `Test`.

---

## 2. Kết quả Học Không Giám sát: Giảm chiều (`PCA`, `t-SNE`) & Phân cụm (`K-Means`)

### 2.1. Phổ Phương sai Giải thích của `PCA` trên `BRISC 2025` (`n = 1600` mẫu cân bằng 4 lớp)
- Hai trục chính đầu tiên giải thích **`PC1 = 20.70%`** và **`PC2 = 8.61%`** phương sai toàn cục.
- Chỉ cần **`80` thành phần chính** để giữ lại `80%` thông tin, **`158` thành phần** để giữ lại `90%` thông tin, và **`242` thành phần** để bảo toàn `95%` phương sai (nén chiều từ `682` xuống `242` chiều, giảm **`64.5%`** số chiều nhiễu dư thừa).

### 2.2. Phân cụm `K-Means` & Trực quan hóa Đa tạp `t-SNE`

| Thực nghiệm Không Giám sát | Số cụm `k` | Silhouette Score | Davies-Bouldin (↓) | NMI (so với nhãn thực) | ARI | Cluster Purity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BRISC 2025` (Tách Nhị phân Có u / Không u) | `2` | `0.1715` | `2.0372` | `0.1159` | `0.1094` | `41.25%` |
| `BRISC 2025` (4 Lớp: `No Tumor, Glioma, Meningioma, Pituitary`) | `4` | `0.1093` | `2.3498` | `0.1571` | `0.1308` | `49.12%` |
| Liên bộ dữ liệu `DS1 – DS4` (Đo mức độ lệch miền `Domain Shift`) | `4` | `0.2800` | `1.2319` | `0.7144` | `0.5568` | `72.50%` |

**Nhận xét học thuật từ trực quan hóa [fig4_unsupervised_pca_tsne_kmeans.png](../../../image/tuan1/fig4_unsupervised_pca_tsne_kmeans.png):**
1. **Giới hạn của phép chiếu tuyến tính 2D (`PCA 2D`):** Trên mặt phẳng `(PC1, PC2)`, nhóm `Pituitary` và `No Tumor` bắt đầu tách xu hướng nhưng `Glioma` và `Meningioma` còn chồng lấn mạnh do biến thiên góc cắt (`Axial / Coronal / Sagittal`) chiếm phương sai lớn hơn tổn thương cục bộ.
2. **Cấu trúc đa tạp phi tuyến (`t-SNE 2D`):** Phép nhúng `t-SNE` tách rõ các cụm con theo giải phẫu và bệnh lý; đặc biệt trên biểu đồ liên bộ dữ liệu `DS1–DS4`, lát cắt 3 kênh `[FLAIR, T1ce, T2]` của `BraTS2020 (DS4)` tạo thành một miền phân bố tách biệt hoàn toàn khỏi ảnh 2D đơn kênh `DS1–DS3` (`Purity = 72.50%`), chứng minh trực quan hiện tượng **Domain Shift** và lý giải vì sao cần tinh chỉnh thích nghi miền bằng **`ViT-LoRA` + `MedSAM-LoRA`**.

---

## 3. Lý giải Lựa chọn Thước đo Đánh giá (Evaluation Metrics Rationale)
- **`Tumor Recall / Sensitivity` (Mục tiêu lâm sàng ưu tiên hàng đầu `≥ 95%`):** Trong sàng lọc u não, sai số âm tính giả (`False Negative` — bỏ sót bệnh nhân có khối u) gây hậu quả lâm sàng nghiêm trọng và làm nhánh 2 (`MedSAM-LoRA`) không bao giờ được kích hoạt.
- **`Macro F1-Score` & `Macro Recall`:** Đánh giá công bằng năng lực phân biệt cả 4 nhóm bệnh lý (`No Tumor`, `Glioma`, `Meningioma`, `Pituitary`) khi phân bố số lượng mẫu giữa các lớp không đồng đều.
- **`ROC-AUC`:** Đo lường khả năng phân tách xác suất độc lập với ngưỡng quyết định $\tau$, phục vụ trực tiếp cho kỹ thuật **Threshold Moving** ($\tau \in [0.35, 0.40]$).
- **`Dice Score`, `IoU` & `HD95` (cho nhánh phân vùng):** `Dice/IoU` đo mức độ chồng lấp diện tích khối u, trong khi khoảng cách Hausdorff phân vị 95% (`HD95`, đơn vị `px`) kiểm soát sai số ranh giới ngoại vi phục vụ lập kế hoạch xạ trị/phẫu thuật.

---

## 4. Bảng Đối sánh Định lượng: `PCA + Random Forest` & `PCA + SVM (RBF)` vs. `ViT` & `ViT-LoRA`

### 4.1. Phân loại Đa lớp trên Dataset 3 — `BRISC 2025` (4 Lớp Bệnh lý)
- Cấu hình tối ưu chọn trên tập `Val (n = 900)` không rò rỉ:
  - **`PCA + Random Forest`:** `64` thành phần chính (`75.5%` phương sai), `n_estimators = 500`, `max_depth = None` (thời gian huấn luyện `2.74s`).
  - **`PCA + SVM (RBF)`:** `128` thành phần chính (`85.8%` phương sai), `C = 10.0`, `gamma = 'scale'` (thời gian huấn luyện `1.91s`).

| Mô hình / Phương pháp | Nhóm Mô hình | Tham số Khả huấn | Tập Test (`n`) | Accuracy | Macro Precision | Macro Recall | Macro F1 | Tumor Recall (Độ nhạy) | Macro AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PCA (64) + Random Forest** | Classical ML | `500 trees` | `900` | `84.44%` | `85.23%` | `84.35%` | `84.51%` | **`97.36%`** | `96.86%` |
| **PCA (128) + SVM (RBF, C=10.0)** | Classical ML | `RBF SVs (d=128)` | `900` | `90.11%` | `90.20%` | `90.14%` | `90.09%` | **`97.64%`** | `98.52%` |
| **ViT Linear Probing (Tuần 2)** | ViT Baseline | `772 (~0.01%)` | `400` | `82.75%` | `82.74%` | `82.75%` | `82.63%` | **`96.33%`** | `—` |
| **ViT Full Fine-tuning (Tuần 2)** | ViT Baseline | `5.50M (100%)` | `200` | `72.00%` | `74.09%` | `72.00%` | `68.39%` | **`86.67%`** | `—` |
| **ViT-LoRA (r=8, α=16 — Tuần 3)** | PEFT Proposed | `0.80M (0.92%, LoRA r=8)` | `900` | `98.11%` | `98.12%` | `98.08%` | `98.10%` | **`99.58%`** | `99.94%` |

### 4.2. Kiểm định Chéo `5-Fold Stratified CV` trên Dataset 1 — `Navoneel` (`n = 253`, Dữ liệu Nhỏ)
- Trên dữ liệu ít mẫu (`253` ảnh), mỗi Fold tách riêng tập `Inner-Val` từ 4 Fold huấn luyện để chọn số chiều `PCA` và siêu tham số `C` / `max_depth`.

| Mô hình / Phương pháp (5-Fold CV) | Nhóm Mô hình | Tham số Khả huấn | Accuracy (Pooled) | Precision | Tumor Recall (Độ nhạy) | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PCA + Random Forest (5-Fold CV)** | Classical ML | `Ensemble Trees` | `78.66%` | `78.21%` | **`90.32%`** | `83.83%` | `86.88%` |
| **PCA + SVM (RBF, 5-Fold CV)** | Classical ML | `RBF Support Vectors` | `82.21%` | `85.71%` | **`85.16%`** | `85.44%` | `88.41%` |
| **ViT Linear Probing (Tuần 2)** | ViT Baseline | `386 (~0.01%)` | `77.47%` | `81.82%` | **`81.29%`** | `81.55%` | `83.30%` |
| **ViT Full Fine-tuning (Tuần 2)** | ViT Baseline | `5.50M (100%)` | `88.54%` | `92.00%` | **`89.03%`** | `90.49%` | `93.69%` |
| **ViT-LoRA (r=8 + Threshold Moving — Tuần 3)** | PEFT Proposed | `0.30M (0.34%, LoRA r=8)` | `89.72%` | `88.62%` | **`95.48%`** | `91.93%` | `95.92%` |

### 4.3. Thảo luận & Kết luận Thực nghiệm (Biểu đồ [fig_classical_ml_vs_vit_comparison.png](../../../image/tuan2/fig_classical_ml_vs_vit_comparison.png))
1. **Hiệu quả đáng ghi nhận của Học máy Cổ điển kết hợp giảm chiều (`PCA + SVM RBF`):** Khi kết hợp đặc trưng bức xạ - bất đối xứng bán cầu với `PCA` và hạt nhân phi tuyến `RBF`, `PCA + SVM` đạt **`90.11%`** Accuracy và **`97.64%`** Tumor Recall trên tập Test `BRISC 2025 (n = 900)` chỉ sau `1.91` giây huấn luyện CPU — vượt qua `ViT Linear Probing` (`82.75%`) và `ViT Full Fine-tuning` chưa hội tụ ổn định ở Tuần 2 (`72.00%`), đồng thời vượt `ViT Linear Probing` trên `DS1` dữ liệu nhỏ (`82.21%` so với `77.47%`).
2. **Giới hạn cấu trúc của `PCA + SVM / Random Forest`:** Các mô hình cổ điển chỉ dự đoán nhãn toàn ảnh (`Image-level Label`) dựa trên thống kê nén toàn cục nên đánh mất tương quan không gian tầm xa giữa các patch và **không thể sinh bản đồ chú ý hay hồi quy hộp giới hạn (`Bounding Box`)** để dẫn đường tự động cho `MedSAM` ở Nhánh 2.
3. **Ưu thế toàn diện của `ViT-LoRA (r = 8)`:** Tinh chỉnh `< 1%` tham số trên các tầng Self-Attention giúp `ViT-LoRA` đạt **`98.11%` Accuracy, `98.10%` Macro-F1, `99.58%` Tumor Recall (`AUC = 99.94%`)** trên `BRISC 2025` và **`95.48%` Tumor Recall** trên `DS1 (5-Fold CV)`, đồng thời cung cấp trực tiếp `Hybrid Prompt` (`Box IoU = 71.90%`) cho `MedSAM-LoRA`.
