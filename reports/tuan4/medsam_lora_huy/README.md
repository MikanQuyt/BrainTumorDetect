# MedSAM-LoRA và Box Padding — Thái Văn Huy (23130068)

**Đã hoàn tất train/evaluate MRI tuần 4 ngày 28/11/2026.**

| Kết quả | Giá trị |
|---|---:|
| Dữ liệu DS2 segmentation | Train 1.534 / validation 329 / test 329 |
| Train | 14 epoch, early stopping; best epoch 9 |
| Best validation loss | 0,04065709 |
| Padding chọn trên validation | **0%** |
| Test tự động, Mean Dice | **0,7725** |
| Test tự động, Mean IoU | **0,6733** |
| Test tự động, Mean HD95 | **21,58 pixel** |

[Báo cáo đầy đủ](BAO_CAO_TUAN4.md) gồm baseline, 0%/8%, oracle riêng, giới hạn
và đường dẫn checkpoint. [Kết quả từng ảnh và JSON/CSV/log](results/).

Đối chiếu bàn giao ngày 01/12/2026: 5.264 dòng, 16 nhóm, metric/ID/history và source
hash nhất quán; xem [verification.json](results/verification.json). Lượt đối chiếu
không train/evaluate GPU hoặc chạy lại unittest; 84/84 tests CPU được ghi nhận
trong bước chuẩn bị ngày 27/11/2026.

[Notebook](../../../notebooks/Week4_MedSAM_LoRA_DS2_Huy.ipynb) ·
[Hướng dẫn chạy](../../../experiments/HUONG_DAN_TUAN4_HUY.md) ·
[Checkpoint trên Drive](https://drive.google.com/drive/folders/1IcW693-weWst-3VDZmcLS6BeYGYE5RbP).

Tập mask chỉ có ảnh có u; không suy ra specificity trên ảnh không u. Chia theo
nhóm ảnh trùng chính xác, chưa chứng minh độc lập theo bệnh nhân. Kết quả oracle
dùng hộp chuẩn không được gọi là kết quả tự động. Mã nguồn dùng lại kiến trúc
MedSAM-LoRA/loss/metrics chung của nhóm; các file Huy bổ sung dành cho thí nghiệm DS2.
