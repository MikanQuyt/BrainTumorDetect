# Tuần 6 · Kiểm thử chéo Indk214 + BRISC 2025 → Navoneel

**Thái Văn Huy · 23130068 · 12/12/2026**

ViT-LoRA được huấn luyện mới trên Indk214 và BRISC 2025, khởi tạo từ ViT-Base/16 ImageNet. Toàn bộ 253 ảnh Navoneel (155 có u, 98 không u) được chấm sau khi khóa checkpoint và ngưỡng trên validation nguồn. Các ảnh Navoneel chỉ được đọc ở bước so khớp ảnh để loại rò rỉ và ở bước đánh giá cuối. Nhãn Navoneel chỉ dùng để tính chỉ số cuối.

## 1. Chia dữ liệu và loại ảnh gần trùng

| Nguồn | Train trước lọc | Train dùng | Validation trước lọc | Validation dùng |
|---|---:|---:|---:|---:|
| Indk214 | 6.461 | 4.156 | 1.393 | 1.331 |
| BRISC 2025 | 4.200 | 3.222 | 900 | 896 |
| **Tổng** | **10.661** | **7.378** | **2.293** | **2.227** |

Dùng split Indk214 của Huy ở Tuần 3 và split theo nhóm BRISC 2025 trong annotation của dự án. Nhãn nguồn gồm không u, glioma, meningioma và pituitary. Các ảnh thuộc phần segmentation tham gia qua nhãn loại u. Ở Navoneel, xác suất có u bằng tổng xác suất ba loại u.

- Trước huấn luyện, đối chiếu 12.954 ảnh nguồn với 253 ảnh Navoneel bằng băm pixel, pHash và tương quan cường độ sau thu nhỏ. So sánh bản gốc, bản crop và trường hợp lật ngang. Cận chấp nhận là Hamming pHash ≤ 10 và tương quan ≥ 0,965. Áp dụng thêm danh sách dHash của nhóm.
- Loại **421 ảnh nguồn nghi trùng Navoneel** khỏi train/validation và **2.928 ảnh train nghi trùng validation nguồn**. Tập đánh giá Navoneel giữ đủ 253 ảnh. Quy tắc lọc bảo thủ ở cấp ảnh có thể loại cả cặp chỉ tương tự và bỏ sót biến thể qua phép biến đổi khác. [Kiểm kê các bản ghi bị loại](results/exclusions.csv) · [Thống kê lọc](results/source_audit.json)

## 2. Huấn luyện và chọn ngưỡng

ViT-Base/16, LoRA rank 8, alpha 16, phân loại bốn lớp. Cắt sọ, chuyển xám, CLAHE và resize 224 × 224. Huấn luyện 5 epoch trên RTX 3050 Ti Laptop với batch size 20, seed 42, AMP FP16, AdamW và cross-entropy với label smoothing 0,05. Augmentation gồm lật ngang và thay đổi nhẹ cường độ.

Checkpoint epoch **2** tối đa hóa trung bình ROC-AUC nhị phân trên hai bộ validation nguồn. Ở checkpoint đó, AUC Indk214 = **0,9986**, BRISC 2025 = **0,9978**. Ngưỡng **0,85** tối đa hóa trung bình balanced accuracy trên hai nguồn, tìm trên lưới từ 0,05 đến 0,95. [Lịch sử huấn luyện](results/training_history.csv) · [Chi tiết chọn checkpoint và ngưỡng](results/selection.json)

## 3. Kết quả Zero-shot trên Navoneel

| Chỉ số trên 253 ảnh | Giá trị |
|---|---:|
| **ROC-AUC** | **0,9053** |
| **Average Precision (AP)** | **0,9418** |
| PR-AUC theo quy tắc hình thang | 0,9416 |
| Accuracy | 66,80% |
| Precision có u | 97,33% |
| Recall có u | 47,10% |
| Specificity | 97,96% |
| F1 có u | 0,6348 |

| Nhãn thật ở ngưỡng 0,85 | Dự đoán không u | Dự đoán có u |
|---|---:|---:|
| Không u | 96 | 2 |
| Có u | 82 | 73 |

ROC-AUC và AP mô tả khả năng xếp hạng qua nhiều ngưỡng. Khi áp ngưỡng 0,85 đã chọn trên nguồn, mô hình chỉ phát hiện 73/155 ảnh có u và bỏ sót 82 ảnh. Recall 47,10% cho thấy ngưỡng nguồn chuyển sang Navoneel với độ nhạy thấp.

Ở ngưỡng đối chiếu cố định 0,50, mô hình có 85 TP, 70 FN, 95 TN và 3 FP (Accuracy 71,15%, Recall 54,84%, Specificity 96,94%, F1 69,96%). Ở ngưỡng sàng lọc chuẩn của dự án τ = 0,35 và 0,40 (tính trực tiếp từ `predictions_navoneel.csv`), mô hình đạt 90 TP, 65 FN, 95 TN và 3 FP (Accuracy 73,12%, Recall 58,06%, Specificity 96,94%, Precision 96,77%, F1 72,58%).

![Confusion Matrix, ROC và Precision–Recall của Navoneel](../../../image/tuan6/huy/navoneel_zero_shot.png)

[Confusion Matrix CSV](results/confusion_matrix.csv) · [ROC CSV](results/roc_curve.csv) · [Precision–Recall CSV](results/precision_recall_curve.csv) · [253 dự đoán](results/predictions_navoneel.csv) · [Tái tính độc lập](results/verification.json)

## 4. Chạy lại

Dùng môi trường Python 3.12 Tuần 3/4 có PyTorch CUDA và NumPy ≥ 2.0. Giải nén các bộ Kaggle gốc. Tham số indk-root chứa dataset/indk214, brisc-root chứa dataset/brisc2025, còn navoneel-root là thư mục có yes/ và no/. Dùng ds2_annotations.json Huy đã tạo ở Tuần 3. Script tự dùng annotation BRISC trong dataset/ds3_annotations.json của dự án.

    python -m data.prepare_scenario_a_huy --indk-root <indk-root> --indk-annotations <week3-ds2-annotations.json> --brisc-root <brisc-root> --navoneel-root <navoneel-root> --out runs/huy_week6/prepared
    python -m engine.train_scenario_a_huy train --prepared runs/huy_week6/prepared --out runs/huy_week6/train --epochs 5 --batch-size 20
    python -m engine.train_scenario_a_huy evaluate --checkpoint runs/huy_week6/train/best_adapter.pt --navoneel <navoneel-root> --out runs/huy_week6/test

Thêm tùy chọn --backbone với đường dẫn snapshot cục bộ của google/vit-base-patch16-224-in21k vào hai lệnh ViT nếu cần. Hai pha train và evaluate có lệnh riêng. Chỉ pha đánh giá nhận đường dẫn Navoneel. Lượt train có thể tiếp tục theo epoch bằng --resume với cùng cấu hình.

[Indk214 trên Kaggle](https://www.kaggle.com/datasets/indk214/brain-tumor-dataset-segmentation-and-classification) · [Công bố BRISC 2025](https://www.nature.com/articles/s41597-026-06753-y) · [Navoneel trên Kaggle](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection)
