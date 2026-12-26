# Navoneel-40 · Bộ tham chiếu tự gán nhãn

**Bộ thực nghiệm cho Tuần 5 của Thái Văn Huy.** Đây là 40 ảnh dương tính tự chọn từ bộ Navoneel Kaggle. Mỗi outer-test fold của Tuần 3 đóng góp 8 ảnh. Nhãn phân vùng trên lát ảnh gốc được Codex khoanh thủ công bằng polygon khi xem ảnh, trước khi xem mask dự đoán hoặc tính Dice và IoU. Bộ nhãn chưa được chuyên gia y khoa xác nhận. Điểm đo phản ánh độ khớp với bộ tham chiếu này. [Nguồn ảnh Navoneel trên Kaggle](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection)

## Chọn ảnh và gán nhãn

- Chọn 8 ảnh có nhãn `yes` mỗi fold bằng thứ tự SHA-256 của chuỗi `seed|sample_id`, giữ một ảnh mỗi nhóm trùng pixel của Tuần 3. Seed là `huy-week5-navoneel40-v1`.
- Thay `Y115.JPG` bằng `Y86.JPG` sau khi rà vì vùng bất thường khó phân biệt trên ảnh đầu. Thay `Y49.JPG` bằng `Y27.jpg` vì `Y49.JPG` và `Y107.jpg` có hình ảnh gần trùng khi nhìn trực tiếp. Hai ảnh thay thuộc cùng fold với ảnh ban đầu. Chi tiết nằm trong `annotations.json`.
- Khoanh phần tổn thương chính nhìn thấy trên lát ảnh và các ổ bổ sung nếu thấy rõ. Với tổn thương dạng vòng thì giữ phần trung tâm nằm trong bờ. Loại phần tín hiệu lan quanh nếu nhìn được ranh giới. Cột `boundary_visibility` phân biệt bờ tương đối rõ (`clearer`) hoặc bờ ước lượng (`approximate`) trên chính ảnh đầu vào.
- Đối chiếu mọi đường viền trên ảnh gốc và kiểm tra mask có đúng kích thước, giá trị nhị phân và vùng u khác rỗng. Việc tự chọn mẫu dương tính và thay các ca khó ảnh hưởng đến cách tổng quát hóa kết quả. Audit theo nhóm ảnh trùng của Tuần 3 ở mức pixel, nên tính độc lập theo bệnh nhân chưa được xác minh.

## Tệp để chạy lại

| Tệp | Nội dung |
|---|---|
| `annotations.json` | ID ảnh, fold, SHA-256 ảnh gốc, kích thước, polygon và ghi chú |
| `masks/` | 40 PNG nhị phân trên lưới pixel ảnh gốc |
| `manifest.csv` | Ghép đúng ID ảnh trong kết quả end-to-end với mask tham chiếu |

Để tạo lại ảnh mask từ polygon, dùng thư mục cha của `dataset/navoneel` làm `--root`.

```text
python -m data.rasterize_huy_navoneel40 --root <root> --annotations reports/tuan5/huy_ds12/navoneel40/annotations.json --out runs/huy_week5/navoneel40
```

Để chấm mask dự đoán đã lưu của Tuần 5 với bộ nhãn đã đóng băng:

```text
python -m engine.score_huy_week5_gold --run runs/huy_week5 --manifest reports/tuan5/huy_ds12/navoneel40/manifest.csv --out runs/huy_week5/navoneel40_scores
```
