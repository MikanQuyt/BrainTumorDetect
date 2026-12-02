# Tuần 4 — MedSAM-LoRA trên DS2 và khảo sát Box Padding

**Thái Văn Huy · 23130068.** Lượt train/evaluate hoàn tất ngày 28/11/2026;
đối chiếu và đóng gói bàn giao ngày 01/12/2026.

## 1. Kết quả chính

Đã huấn luyện và đánh giá MedSAM-LoRA trên 2.192 cặp MRI/mask của DS2 indk214.
Train dừng sớm sau **14 epoch**, checkpoint tốt nhất ở **epoch 9**, validation
loss **0.04065709**. Padding mặc định chọn trên validation là **0%**.
Kết quả test tự động dùng hộp ViT: **Mean Dice 0,7725; Mean IoU 0,6733;
Mean HD95 21,58 pixel** trên 329 ảnh. Dice/IoU là chỉ số vùng phân đoạn,
không phải accuracy phân loại và không so trực tiếp với Mean Box IoU tuần 3.

## 2. Dữ liệu và cách chia tập

DS2 indk214 có hai phần: 7.023 ảnh chỉ có nhãn phân loại và 2.192 cặp ảnh/mask.
Tuần 4 chỉ huấn luyện segmentation trên phần có mask, không gán mask rỗng giả cho
ảnh classification-only. Các mask đều chứa u.

| Tập | Glioma | Meningioma | Pituitary | Tổng | Tỷ lệ |
|---|---:|---:|---:|---:|---:|
| Train | 388 | 495 | 651 | 1.534 | 69,98% |
| Validation | 83 | 106 | 140 | 329 | 15,01% |
| Test | 83 | 107 | 139 | 329 | 15,01% |

Giữ split segmentation tuần 3. Mask và ảnh được crop đồng bộ; ảnh dùng crop/CLAHE,
resize RGB 1024×1024, chuẩn hóa min-max theo ảnh; mask resize nearest-neighbor.
Ảnh trùng chính xác được gom nhóm trước khi chia; chưa xác minh độc lập theo bệnh nhân
hoặc ảnh gần trùng. Train dùng lật/xoay 90° đồng bộ ảnh/mask, GT box jitter ±10 pixel.

Lưu ý về nguồn hộp ViT tuần 3: phần classification đã gộp ảnh từ `Training` và
`Testing` gốc rồi chia lại theo nhóm; không giữ nguyên Kaggle `Testing` làm test.
Split classification cuối là 4.927/1.064/1.032, trong đó 3 ảnh chuyển từ train tuần 2
sang test do mở rộng kiểm tra trùng. Split ở đây là split của pipeline, không phải
split chính thức của nhà cung cấp. Giới hạn này phải giữ khi đối chiếu nghiên cứu khác.

## 3. Mô hình và huấn luyện

| Thành phần | Cấu hình đã chạy |
|---|---|
| Nền tảng | Kiến trúc MedSAM-LoRA dùng chung của nhóm, MedSAM ViT-B pretrained |
| LoRA | r=8, α=16; Query/Value của cả 12 khối attention |
| Cập nhật | LoRA + toàn bộ mask decoder; đóng băng trọng số gốc image encoder và prompt encoder |
| Tham số | 94.030.384 tổng; 4.353.252 cập nhật (4,6296%); LoRA 294.912; decoder 4.058.340 |
| Optimizer | AdamW, LR LoRA/decoder 1e-4, weight decay 0,01; cosine scheduler |
| Loss | 0,5 Dice + 0,5 Focal, γ=2, α=0,25 |
| Lịch train | Tối đa 15 epoch; early stopping patience 5, min_delta 1e-4; seed 42 |
| Bộ nhớ | Batch 1, gradient accumulation 8, AMP, gradient checkpointing |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop GPU, VRAM 4 GiB; Torch 2.6.0+cu126 |
| Kết thúc | Epoch 14; 5 epoch liên tiếp không cải thiện đủ; dùng best epoch 9 để evaluate |

Tổng thời gian các epoch trong `history.csv` là **13.01 giờ**; không tính toàn bộ
thời gian tải/cài đặt, thời gian ngắt phiên hoặc lượt đánh giá cuối. Không cache image
embeddings lúc train image-encoder LoRA. Checkpoint latest lưu optimizer, scheduler,
AMP scaler, RNG, bộ đếm và bản model tốt nhất để resume tại ranh giới epoch.

## 4. Chọn checkpoint và padding

Checkpoint được chọn bằng **GT-box validation loss nhỏ nhất**, không dùng test.
Sau đó dùng đúng checkpoint này, cùng ảnh và cùng hộp ViT gốc để so sánh padding.
ViT lấy từ checkpoint DS2 tuần 3, ngưỡng phát hiện đã chốt 0,40; hộp chưa padding.
Không dùng CSV localization tuần 3 đã mở rộng hộp để tránh padding hai lần.

8% theo quy ước repo là tổng chiều rộng/chiều cao tăng 8%, tức 4% mỗi phía;
hộp được clip trong ảnh. Không train hai mô hình khác nhau cho hai mức padding.

| Padding | Validation Mean Dice, hộp ViT |
|---|---:|
| 0% | 0.78488204 |
| 8% | 0.77458304 |

**Chọn 0% trên validation**, ghi `padding_selection.json` trước khi đánh giá test.
Baseline pretrained được đánh giá cùng ảnh, hộp và padding. Baseline riêng có
validation Dice tốt hơn ở 8%; không mặc định áp padding của LoRA cho mọi mô hình.

## 5. Test tự động — hộp do ViT dự đoán

| Mô hình | Padding | Mean Dice | Mean IoU | Mean HD95 (pixel) |
|---|---:|---:|---:|---:|
| MedSAM pretrained | 0% | 0.7241 | 0.6119 | 24.03 |
| MedSAM pretrained | 8% | 0.7431 | 0.6376 | 23.22 |
| MedSAM-LoRA | 0% | 0.7725 | 0.6733 | 21.58 |
| MedSAM-LoRA | 8% | 0.7610 | 0.6555 | 23.02 |

So cùng padding 0%, LoRA tăng **4.85 điểm phần trăm Dice** so với pretrained.
Nếu mỗi variant dùng padding tốt hơn trên validation (pretrained 8%, LoRA 0%),
chênh lệch Dice test là **2.94 điểm phần trăm**. Đây là một lượt chạy,
chưa có lặp nhiều seed hoặc kiểm định thống kê để kết luận mức cải thiện tổng quát.

### Theo lớp — MedSAM-LoRA, hộp ViT, padding 0%

| Lớp | Số ảnh test | Mean Dice | Mean IoU |
|---|---:|---:|---:|
| glioma | 83 | 0.7109 | 0.6168 |
| meningioma | 107 | 0.7312 | 0.6199 |
| pituitary | 139 | 0.8412 | 0.7483 |

Các nhóm đều có 329 ảnh, 0 mask dự đoán rỗng; 329/329 ca có HD95 xác định.
Cache có 658 hộp val/test và không có detector miss ở ngưỡng 0,40 trong tập mask này.
Code vẫn giữ trường hợp detector miss như thất bại (mask rỗng, Dice/IoU=0).

## 6. Oracle — hộp chuẩn lấy từ mask, chỉ để tham chiếu

| Mô hình | Padding | Mean Dice | Mean IoU | Mean HD95 (pixel) |
|---|---:|---:|---:|---:|
| MedSAM pretrained | 0% | 0.8421 | 0.7392 | 11.81 |
| MedSAM pretrained | 8% | 0.8659 | 0.7734 | 10.83 |
| MedSAM-LoRA | 0% | 0.9251 | 0.8634 | 6.02 |
| MedSAM-LoRA | 8% | 0.9105 | 0.8391 | 7.60 |

Dice LoRA oracle 0% **0,9251** không phải kết quả pipeline tự động. Khoảng cách
với auto 0,7725 gợi ý chất lượng hộp đầu vào còn hạn chế kết quả; không chứng minh
một thay đổi detector cụ thể sẽ đạt toàn bộ chênh lệch đó.

Ngưỡng mask cố định 0,5, sigmoid logits trước khi nội suy xác suất về kích thước
ảnh crop tuần 3. HD95 theo pixel, không phải mm; khi một mask rỗng thì HD95 không
xác định, không thay bằng 0. Tập segmentation toàn ảnh có u nên không suy ra
specificity trên ảnh không u hoặc chất lượng sử dụng lâm sàng.

## 7. Đối chiếu và tệp bàn giao

Ngày 01/12/2026 tính lại Dice/IoU từ số pixel giao và diện tích; đối chiếu đủ
5.264 dòng = 658 ảnh × 2 mô hình × 2 kiểu hộp × 2 padding, 16 nhóm × 329 ảnh.
Mean/SD/median tổng thể và mean theo lớp khớp JSON; ID val/test không giao nhau;
quyết định padding khớp validation; history/completion nhất quán. Hash 10 file
train/data/model/loss/metric khớp identity đã lưu. Kiểm tra cú pháp Python và notebook.

Đối chiếu bàn giao dùng output đã export; không chấm lại từ raw MRI/mask, không
train/evaluate GPU lại và không chạy lại suite unittest ở lượt đóng gói này.
Suite 84/84 tests CPU được ghi nhận ở bước chuẩn bị ngày 27/11/2026; đó không phải
thước đo chất lượng MRI. Chi tiết phạm vi: [verification.json](results/verification.json).

- [Notebook tái lập](../../../notebooks/Week4_MedSAM_LoRA_DS2_Huy.ipynb).
- [Notebook làm việc trên Colab](https://colab.research.google.com/drive/1z82kCB06v-hUZd9UI4RpTjMC5qlSSQXg).
- [Hướng dẫn cấu hình và chạy](../../../experiments/HUONG_DAN_TUAN4_HUY.md).
- [Config](results/config.json), [manifest](results/data_manifest.json), [history](results/history.csv).
- [Completion](results/training_complete.json), [padding](results/padding_selection.json).
- [Tổng hợp](results/evaluation_summary.json), [từng ảnh](results/segmentation_predictions.csv).
- [Cache hộp ViT chưa padding](results/raw_vit_prompts.json).
- [Checkpoint/log gốc trên Drive](https://drive.google.com/drive/folders/1IcW693-weWst-3VDZmcLS6BeYGYE5RbP).
- [loss_best.pth — epoch 9](https://drive.google.com/file/d/19CurR8NnFCQoJHllOpwrrBfHK9iwzBXo/view).
- [loss_latest.pth — epoch 14, resume](https://drive.google.com/file/d/1I5Z8Ka-zaFDsvcIDc-Aj-PyL94xQOxSf/view).

Checkpoint là phần LoRA + decoder; khi nạp phải có MedSAM pretrained và snapshot
code/config tương ứng. Không đưa `.pth`, raw MRI hoặc môi trường Python vào Git.
JSON/CSV/log bàn giao chuẩn hóa xuống dòng LF; cache hộp ViT giữ nguyên byte để
khớp SHA256 của checkpoint. Việc chuẩn hóa không đổi số liệu.

![Learning curves và khảo sát padding](results/learning_and_padding.png)

## 8. Đóng góp và nguồn

Phần Huy bổ sung loader/kiểm tra DS2, trainer/resume, xuất hộp ViT gốc, khảo sát
padding, bộ hỗ trợ gradient checkpointing, notebook và báo cáo. Dùng lại kiến trúc
`models/medsam_lora.py`, loss/metrics dùng chung của nhóm; không nhận là tự xây
MedSAM hay tự thiết kế toàn bộ kiến trúc nền tảng.

- [MedSAM chính thức](https://github.com/bowang-lab/MedSAM).
- [SAM chính thức](https://github.com/facebookresearch/segment-anything).
- [LoRA](https://arxiv.org/abs/2106.09685).
- [DS2 indk214](https://www.kaggle.com/datasets/indk214/brain-tumor-dataset-segmentation-and-classification).
