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

## 3. Lý giải Lựa chọn Thước đo & Quy ước Phân biệt Tránh Nhầm lẫn
- **`Tumor Recall / Sensitivity` (Độ nhạy phát hiện có u — mục tiêu thiết kế sàng lọc nội bộ `> 95%`):** Tính trên bài toán nhị phân **Có u vs. Không u** ($P(\text{Tumor}) = 1 - P(\text{No Tumor})$). Bỏ sót ca có u (`False Negative`) làm tăng nguy cơ bỏ lỡ tổn thương trong luồng hỗ trợ sàng lọc và khiến Nhánh 2 (`MedSAM-LoRA`) không bao giờ được gọi.
- **`Macro Recall` & `Macro F1-Score` (Trung bình cộng đều các lớp):** Trên `BRISC 2025` (`4` lớp: `No Tumor, Glioma, Meningioma, Pituitary`), `Macro Recall` và `Macro F1` đo năng lực phân biệt **đúng tên từng loại u** (khắt khe hơn `Tumor Recall`). Trên `DS1` (`2` lớp), cần phân biệt rõ **`Tumor F1 / Tumor Precision`** (chỉ tính trên lớp dương `Có u`) với **`Macro F1 / Macro Recall`** (trung bình đều cả 2 lớp `Không u` và `Có u`).
- **`Macro ROC-AUC (OvR, 4 lớp)` vs. `Binary ROC-AUC (Có u / Không u)`:** Đo khả năng phân tách xác suất độc lập ngưỡng quyết định, làm cơ sở cho kỹ thuật **Threshold Moving** ($\tau \in [0.35, 0.40]$).
- **`Box IoU` (Nhánh 1) vs. `Mask Dice`, `Mask IoU` & `HD95` (Nhánh 2):** `Box IoU` đo độ khớp **khung chữ nhật** `[x1, y1, x2, y2]` tự sinh; trong khi `Mask Dice` và `Mask IoU` đo độ chồng lấp **diện tích pixel khối u**, còn `HD95` (px) kiểm soát **sai số đường viền** phục vụ phẫu thuật/xạ trị.

---

## 4. Bảng Đối sánh Định lượng: `PCA + Random Forest` & `PCA + SVM (RBF)` vs. `ViT` & `ViT-LoRA`

### 4.1. Phân loại Đa lớp trên Dataset 3 — `BRISC 2025` (4 Lớp Bệnh lý)
- Cấu hình tối ưu chọn trên tập `Val (n = 900)` không rò rỉ:
  - **`PCA + Random Forest`:** `64` thành phần chính (`75.5%` phương sai), `n_estimators = 500`, `max_depth = None` (thời gian huấn luyện `2.74s`).
  - **`PCA + SVM (RBF)`:** `128` thành phần chính (`85.8%` phương sai), `C = 10.0`, `gamma = 'scale'` (thời gian huấn luyện `1.91s`).

| Mô hình / Phương pháp | Nhóm Mô hình | Tham số Khả huấn | Tập Test (`n`) | Accuracy (4 lớp) | Macro Precision (4 lớp) | Macro Recall (4 lớp) | Macro F1 (4 lớp) | Tumor Recall (Độ nhạy Có u) | Macro ROC-AUC (OvR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PCA (64) + Random Forest** | Classical ML | `500 trees` | `900` | `84.44%` | `85.23%` | `84.35%` | `84.51%` | **`97.36%`** | `96.86%` |
| **PCA (128) + SVM (RBF, C=10.0)** | Classical ML | `RBF SVs (d=128)` | `900` | `90.11%` | `90.20%` | `90.14%` | `90.09%` | **`97.64%`** | `98.52%` |
| **ViT Linear Probing (Tuần 2, ViT-Tiny CPU*)** | ViT Baseline | `772 (~0.01%)` | `400` | `82.75%` | `82.74%` | `82.75%` | `82.63%` | **`96.33%`** | `—` |
| **ViT Full Fine-tuning (Tuần 2, ViT-Tiny CPU*)** | ViT Baseline | `5.50M (100%)` | `200` | `72.00%` | `74.09%` | `72.00%` | `68.39%` | **`86.67%`** | `—` |
| **ViT-LoRA (r=8, α=16 — Tuần 3, ViT-Base GPU)** | PEFT Proposed | `0.80M (0.92%, LoRA r=8)` | `900` | `98.11%` | `98.12%` | `98.08%` | `98.10%` | **`99.58%`** | `99.94%` |

> [!WARNING]
> **Lưu ý Công bằng Đối sánh (`*` Confounding Disclosure):** Các mốc `ViT Linear Probing` và `ViT Full Fine-tuning` ở Tuần 2 (Bảng 4.1 & 4.2) chạy trên CPU với backbone **`vit_tiny_patch16_224` (`~5,50M` tham số)** — đầu vào `112×112` trên DS1/DS2 và tập con huấn luyện/kiểm thử giới hạn (`160` ảnh train, `200–400` ảnh test) trên BRISC 2025; trong khi `ViT-LoRA (r=8)` ở Tuần 3 dùng **`google/vit-base-patch16-224-in21k` (`86,6M` tham số, gấp `15,6×`), độ phân giải `224×224`, toàn tập train (`4.200`) / test (`900`) trên GPU** cùng `Focal Loss` và `ViTDetBoxHead`. Do đó, không được quy toàn bộ mức tăng hiệu năng (`+15,4%` đến `+26,1%` Accuracy) chỉ riêng cho cơ chế `LoRA` mà cần diễn giải là **bước tiến tổng hợp của cấu hình hệ thống hoàn chỉnh (Backbone ViT-Base + độ phân giải `224×224` + PEFT LoRA + dữ liệu đầy đủ)**.

### 4.2. Sàng lọc Nhị phân `5-Fold Stratified CV` trên Dataset 1 — `Navoneel` (`n = 253`, Có u / Không u)
- Trên dữ liệu ít mẫu (`253` ảnh: `155` Có u, `98` Không u), bảng dưới báo cáo tường minh bộ chỉ số của **lớp dương (`Tumor`)** cùng **`Macro Recall (2 lớp = Balanced Accuracy)`** để không nhầm với chỉ số đa lớp ở Bảng 4.1.

| Mô hình / Phương pháp (5-Fold CV) | Nhóm Mô hình | Tham số Khả huấn | Accuracy (Nhị phân) | Tumor Precision (Có u) | Tumor Recall (Độ nhạy Có u) | Tumor F1 (Có u) | Macro Recall (TB 2 lớp) | Binary ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PCA + Random Forest (5-Fold CV)** | Classical ML | `Ensemble Trees` | `78.66%` | `78.21%` | **`90.32%`** | `83.83%` | `75.26%` | `86.88%` |
| **PCA + SVM (RBF, 5-Fold CV)** | Classical ML | `RBF Support Vectors` | `82.21%` | `85.71%` | **`85.16%`** | `85.44%` | `81.36%` | `88.41%` |
| **ViT Linear Probing (Tuần 2, ViT-Tiny 112px*)** | ViT Baseline | `386 (~0.01%)` | `77.47%` | `81.82%` | **`81.29%`** | `81.55%` | `76.36%` | `83.30%` |
| **ViT Full Fine-tuning (Tuần 2, ViT-Tiny 112px*)** | ViT Baseline | `5.50M (100%)` | `88.54%` | `92.00%` | **`89.03%`** | `90.49%` | `88.39%` | `93.69%` |
| **ViT-LoRA (r=8 + Threshold Moving — Tuần 3, ViT-Base 224px)** | PEFT Proposed | `0.30M (0.34%, LoRA r=8)` | `89.72%` | `88.62%` | **`95.48%`** | `91.93%` | `88.05%` | `95.92%` |

### 4.3. Thảo luận & Kết luận Thực nghiệm (Biểu đồ [fig_classical_ml_vs_vit_comparison.png](../../../image/tuan2/fig_classical_ml_vs_vit_comparison.png))
1. **Hiệu quả đáng ghi nhận của Học máy Cổ điển kết hợp giảm chiều (`PCA + SVM RBF`):** Khi kết hợp đặc trưng bức xạ - bất đối xứng bán cầu với `PCA` và hạt nhân phi tuyến `RBF`, `PCA + SVM` đạt **`90.11%`** Accuracy (`Macro Recall = 90.14%`, `Tumor Recall = 97.64%`) trên tập Test `BRISC 2025 (n = 900)` chỉ sau `1.91` giây huấn luyện CPU — vượt qua `ViT Linear Probing` (`82.75%`) và `ViT Full Fine-tuning` chưa hội tụ ổn định ở Tuần 2 (`72.00%`), đồng thời vượt `ViT Linear Probing` trên `DS1` dữ liệu nhỏ (`82.21%` so với `77.47%`).
2. **Giới hạn cấu trúc của `PCA + SVM / Random Forest`:** Các mô hình cổ điển chỉ dự đoán nhãn toàn ảnh (`Image-level Label`) dựa trên thống kê nén toàn cục nên đánh mất tương quan không gian tầm xa giữa các patch và **không thể sinh bản đồ chú ý hay hồi quy hộp giới hạn (`Bounding Box`)** để dẫn đường tự động cho `MedSAM` ở Nhánh 2.
3. **Ưu thế toàn diện của `ViT-LoRA (r = 8)`:** Tinh chỉnh `< 1%` tham số trên các tầng Self-Attention của `ViT-Base/16` giúp `ViT-LoRA` đạt **`98.11%` Accuracy, `98.08%` Macro Recall, `98.10%` Macro F1, `99.58%` Tumor Recall (`Macro ROC-AUC = 99.94%`)** trên `BRISC 2025` và **`95.48%` Tumor Recall (`Binary ROC-AUC = 95.92%`)** trên `DS1 (5-Fold CV)`, đồng thời cung cấp trực tiếp `Hybrid Prompt` (`Mean Box IoU = 71.90%` trên toàn bộ `719` ảnh u tập Test) cho `MedSAM-LoRA`.

---

> [!IMPORTANT]
> **Tuyên bố Giới hạn Ứng dụng Y khoa (Clinical Decision-Support Disclaimer):** Các mô hình học máy cổ điển và học sâu trong báo cáo chỉ nhằm mục đích **nghiên cứu khoa học và hỗ trợ ra quyết định (decision-support)**, **không thay thế** kết luận chẩn đoán của bác sĩ chẩn đoán hình ảnh hay xét nghiệm mô bệnh học. Ngưỡng mục tiêu `Tumor Recall > 95%` là tiêu chuẩn thiết kế kỹ thuật nội bộ của nhóm để hạn chế âm tính giả khi thử nghiệm, không phải chứng nhận phê duyệt thiết bị y tế.
