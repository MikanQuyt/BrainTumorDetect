# Tuần 5 · Kiểm thử end-to-end trên Indk214 và Navoneel

**Thái Văn Huy · 23130068**

Tuần 5 dùng các checkpoint tốt nhất từ Tuần 3 và 4 để kiểm thử pipeline hoàn chỉnh. ViT-LoRA tính xác suất có u và tự sinh hộp. Ảnh dưới ngưỡng được ngắt sớm và nhận mask rỗng. MedSAM-LoRA dùng hộp tự sinh để phân vùng, sau đó hậu xử lý và chiếu mask về lưới pixel của ảnh gốc. Hai adapter dùng `r=8`, `alpha=16`. Hộp dùng padding 0% đã chọn trên validation Tuần 4. Ngưỡng mask là 0,50.

## Kết quả đã chạy

| Tập | Phạm vi | Phát hiện u | Dice / IoU sau hậu xử lý |
|---|---|---|---|
| **Indk214 (DS2)** | **1.361 ảnh** test đã giữ lại ở Tuần 3 gồm 1.032 ảnh classification và 329 ảnh segmentation | Recall **99,81%** (1.074/1.076), accuracy **99,63%** | **0,7681 / 0,6662** trên 329 ảnh có mask chuẩn |
| **Navoneel (DS1)** | **253 ảnh** qua 5 fold. Mỗi ảnh chạy đúng một lần với checkpoint ngoài tập huấn luyện của ảnh đó | Recall **95,48%** (148/155), accuracy **89,72%** | Chờ mask chuẩn của bộ 40 ảnh |

Indk214 dùng checkpoint ViT epoch 102, ViTDet Box Head và ngưỡng có u 0,40. Accuracy bốn lớp trên 1.032 ảnh classification là 98,35% theo argmax và 98,26% khi dùng quyết định qua ngưỡng của cascade. Trên 329 ảnh có mask, Dice và IoU trước hậu xử lý lần lượt là 0,7681 và 0,6662 khi làm tròn bốn chữ số. Có 10 mask dự đoán khác rỗng nhưng không giao với mask tham chiếu. Navoneel dùng Attention Rollout + LayerCAM để sinh hộp, với ngưỡng validation `[0.40, 0.40, 0.37, 0.40, 0.40]` tương ứng 5 fold. Ngắt sớm dùng đúng các ngưỡng này trong cả phân loại lẫn phân vùng.

![Ma trận nhầm lẫn Navoneel và Dice/IoU theo lớp Indk214](../../../image/tuan5/huy/tong_hop.png)

[Ảnh minh họa hộp và mask trên Indk214](../../../image/tuan5/huy/vi_du_indk214.png) · [Kết quả Indk214](results/ds2_summary.json) · [Kết quả Navoneel](results/ds1_summary.json) · [Đối chiếu độc lập từ mask đã lưu](results/verification.json)

## Chạy lại

Dùng môi trường Tuần 3/4 đã có PyTorch CUDA. Lượt này chạy bằng Python 3.12, PyTorch 2.6.0+cu126 và các gói trong [requirements-huy-week4.txt](../../../experiments/requirements-huy-week4.txt).

1. Đặt dữ liệu Kaggle đã giải nén trong `<root>/dataset/navoneel` và `<root>/dataset/indk214`. Tham số `--root` nhận thư mục cha của `dataset`.
2. Trỏ `--prepared` đến thư mục `dataset/huy_week3` có `ds1_annotations.json` và `ds2_annotations.json` của lượt huấn luyện. Nếu chỉ có hai bộ dữ liệu gốc, đặt chúng trong `dataset/` của repo rồi chạy `python -m data.prepare_huy_week3` từ gốc repo. Giữ nguyên thứ tự annotation và đối chiếu split với `data_splits.json`.
3. Tạo thư mục checkpoint cục bộ. Dùng đúng bản `loss_best.pth` bên dưới. Mỗi adapter cần backbone gốc tương ứng. ViT mặc định là `google/vit-base-patch16-224-in21k`. Truyền thêm `--vit-base <snapshot>` khi dùng checkpoint ViT gốc đã tải sẵn. Tham số `--medsam` nhận `medsam_vit_b.pth` gốc.

| Tên tệp trong thư mục `--assets` | Nguồn trên Drive |
|---|---|
| `data_splits.json` | `Huy/tuan3/data_splits.json` |
| `vit_ds1_fold1.pth` đến `vit_ds1_fold5.pth` | `Huy/tuan3/ds1/fold_01` đến `fold_05`, đổi tên từng `loss_best.pth` |
| `vit_ds2.pth` | `Huy/tuan3/ds2/fold_01/loss_best.pth` |
| `medsam_lora_ds2.pth` | `Huy/tuan4/medsam_lora_ds2/loss_best.pth` |

```text
python -m engine.eval_huy_week5 --root <root> --prepared <prepared> --assets <assets> --medsam <path-to-medsam_vit_b.pth> --out runs/huy_week5
```

Thêm `--suite ds1` hoặc `--suite ds2` để chạy từng tập. Trên GPU 4 GB, có thể chạy hai lệnh riêng để giải phóng VRAM giữa các tập. Lượt kiểm tra ngắn dùng `--smoke` với một thư mục kết quả riêng. Các CSV lưu dự đoán từng ảnh. Các JSON lưu chỉ số, cấu hình và SHA-256 checkpoint. Mask PNG dự đoán được lưu cục bộ dưới `masks/raw` và `masks/final` trong thư mục đầu ra.

## Chấm Dice và IoU trên 40 ảnh chuẩn Navoneel

Bản Navoneel gốc chỉ có nhãn có u/không u ở cấp ảnh. Để tính Dice và IoU, cần đúng 40 mask tham chiếu độc lập, cùng kích thước và tọa độ với từng ảnh gốc. Tạo CSV có cột `sample_id,mask_path` và đúng 40 dòng. Lấy nguyên `sample_id` từ `ds1_predictions.csv`. `mask_path` có thể là đường dẫn tuyệt đối hoặc tương đối với CSV. Mask nhị phân dùng 0 cho nền và 255 hoặc 1 cho u.

```text
python -m engine.score_huy_week5_gold --run runs/huy_week5 --manifest gold40.csv --out runs/huy_week5/gold40
```

Lệnh chấm từ mask đã lưu, gồm trung bình trên 40 ảnh và trên từng nhóm có u/không u. Ảnh có u bị ngắt sớm nhận Dice = IoU = 0. Hai mask cùng rỗng nhận Dice = IoU = 1 theo quy ước của dự án.
