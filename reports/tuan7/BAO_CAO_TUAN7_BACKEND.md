# BÁO CÁO KIỂM THỬ CHẤP NHẬN BACKEND TUẦN 7 (CHẾ ĐỘ TỰ ĐỘNG)

- **Thời điểm chạy (UTC)**: `2026-12-18T14:26:50Z`
- **Thiết bị thực thi**: `cpu` | **Offline HF Cache**: `True`
- **Phạm vi tuân thủ `kehoach_rutgon.pdf`**: Chế độ tự động (Auto-Only), đầu ra 3 khung (`original_rgb`, `overlay_rgb`, xác suất + diện tích `px`/`mm²`). **Loại trừ hoàn toàn** đường kính Feret, Tumor-to-Brain Ratio, chế độ tương tác/đo độ trễ click và phần giao diện Gradio/Streamlit + User Manual (thuộc phạm vi của Nguyễn Phước Hoàng Quân).

## 1. Tổng quan Kết quả Chấp nhận 40 Ảnh Thực tế (10 ảnh/bộ × 4 bộ dữ liệu)

| Bộ dữ liệu | Phụ trách | Trọng số MedSAM | Số ảnh | Hợp đồng PASS | Phát hiện đúng (U/Không u) | Mean Dice (mẫu có GT u) | Độ trễ trung bình (ms) | Cache Hit Speedup | Hiệu chuẩn mm² |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `ds1_navoneel` | Huy | `medsam_lora` | 10 | 10/10 | 9/10 | 0.1827 (n=6) | 5207.3 | 10.67× (10602→994 ms) | Chưa hiệu chuẩn (`None`) |
| `ds2_indk214` | Huy | `medsam_lora` | 10 | 10/10 | 10/10 | 0.7861 (n=7) | 6876.1 | 27.44× (8659→316 ms) | Chưa hiệu chuẩn (`None`) |
| `ds3_brisc2025` | Hai | `medsam_lora` | 10 | 10/10 | 10/10 | 0.8299 (n=7) | 6923.0 | 20.03× (10437→521 ms) | Chưa hiệu chuẩn (`None`) |
| `ds4_brats2020` | Bao | `medsam_base_fallback` | 10 | 10/10 | 7/10 | 0.7516 (n=7) | 8244.6 | 27.95× (9021→323 ms) | 1.0×1.0 mm² (SRI24) |

> **Lưu ý minh bạch về nguồn trọng số DS4 (BraTS 2020)**: Trọng số `best_medsam_lora.pt` Tuần 4 và bản ViT-LoRA nhị phân đã sửa lỗi của Lâm Gia Bảo hiện lưu trên Google Drive và chưa đồng bộ vào `checkpoints/`. Khi chạy cục bộ không truyền `--brats-medsam-lora-ckpt`, kiểm thử sử dụng `checkpoints/tuan3/bao/loss_best.pth` (bản 4 lớp cũ trước khi sửa nhãn nhị phân — nên 3/3 lát không u vẫn kích hoạt Stage 2 thay vì ngắt sớm như kết quả `97.07%` Specificity trên Colab Tuần 5) kết hợp `checkpoints/medsam_vit_b.pth` gốc (`medsam_base_fallback`).
>
> **Tuyên bố miễn trừ lâm sàng (Clinical Decision-Support Disclaimer)**: Hệ thống chỉ phục vụ mục đích nghiên cứu học thuật và hỗ trợ sàng lọc, khoanh vùng sơ bộ trên ảnh MRI 2D; KHÔNG thay thế chẩn đoán lâm sàng của bác sĩ chuyên khoa Chẩn đoán hình ảnh.

## 2. Kết quả Kiểm thử Ngoại lệ & Tải nặng (Nguyễn Thành Hải — 16 Tình huống)

- **Tổng đạt**: **16/16** (`100%` nếu toàn bộ đạt).

| Mã kiểm thử | Nhóm | Trạng thái | Kỳ vọng | Kết quả thực tế | Thời gian (ms) |
|---|---|---|---|---|---:|
| `edge_01_real_notumor_ds3` | No Tumor | **PASS** | ok=True, early_exit=True, area_px=0 | ok=True, early_exit=True, p_tumor=0.0035, area_px=0 | 274.61 |
| `edge_02_real_notumor_ds2_raw` | No Tumor | **PASS** | ok=True, early_exit=True, area_px=0 | ok=True, early_exit=True, p_tumor=0.0011, area_px=0 | 282.91 |
| `edge_03_missing_file` | Invalid File | **PASS** | ok=False, error_code=FILE_NOT_FOUND | ok=False, error_code=FILE_NOT_FOUND | 0.64 |
| `edge_04_wrong_format_txt` | Invalid Format | **PASS** | ok=False, error_code=UNSUPPORTED_FORMAT | ok=False, error_code=UNSUPPORTED_FORMAT | 0.24 |
| `edge_05_corrupt_fake_png` | Corrupt File | **PASS** | ok=False, error_code=CORRUPT_IMAGE | ok=False, error_code=CORRUPT_IMAGE | 1.87 |
| `edge_06_zero_byte_png` | Corrupt File | **PASS** | ok=False, error_code=CORRUPT_IMAGE | ok=False, error_code=CORRUPT_IMAGE | 0.25 |
| `edge_07_tiny_1x1` | Extreme Size | **PASS** | ok=True, shape=(1,1,3), tiny warning | ok=True, shape=(1, 1, 3), warnings=1 | 7755.62 |
| `edge_08_tiny_16x16` | Extreme Size | **PASS** | ok=True, shape=(16,16,3), contract PASS | ok=True, shape=(16, 16, 3), errs=0 | 8130.64 |
| `edge_09_huge_4096x4096` | Extreme Size | **PASS** | ok=True, shape=(4096,4096,3), no OOM | ok=True, shape=(4096, 4096, 3), early_exit=False | 8058.51 |
| `edge_10_bomb_10000x10000` | Memory Guard | **PASS** | ok=False, error_code=IMAGE_TOO_LARGE | ok=False, error_code=IMAGE_TOO_LARGE | 5.84 |
| `edge_11_uint16_12bit` | Dtype & Depth | **PASS** | ok=True, converted safely to uint8 RGB | ok=True, dtype=uint8, errs=0 | 9285.08 |
| `edge_12_float64_partial_nan_inf` | Numeric Stability | **PASS** | ok=True, 0 RuntimeWarnings, sanitized warning logged | ok=True, rt_warnings=0, svc_warnings=1 | 206.00 |
| `edge_13_all_nan_rejected` | Numeric Stability | **PASS** | ok=False, error_code=NON_FINITE_IMAGE | ok=False, error_code=NON_FINITE_IMAGE | 0.09 |
| `edge_14_rgba_pass_5ch_reject` | Channel Handling | **PASS** | RGBA ok=True (H,W,3); 5ch INVALID_CHANNELS | rgba_ok=True, 5ch_err=INVALID_CHANNELS | 8797.50 |
| `edge_15_unicode_vietnamese_path` | Windows Unicode Path | **PASS** | ok=True on Unicode path | ok=True, errs=0 | 232.87 |
| `edge_16_pixel_spacing_validation` | Tumor Area Calibration | **PASS** | negative/NaN -> INVALID_SPACING; (0.5,1.0) -> calibrated | neg=INVALID_SPACING, nan=INVALID_SPACING, cal_ok=True | 8235.85 |

## 3. Chi tiết 40 Mẫu MRI Thực tế (Chống rò rỉ Tập Test Tuần 5)

| Bộ dữ liệu | Mẫu | Nhãn thật | Dự đoán | P(Tumor) | Ngắt sớm | Diện tích (px) | Diện tích (mm²) | Dice GT | Độ trễ (ms) | Hợp đồng |
|---|---|---|---|---:|---|---:|---:|---:|---:|---|
| `ds1_navoneel` | `Y154.jpg` | Tumor | Tumor | 0.7305 | No | 3176 | None | 0.0000 | 10602.5 | PASS |
| `ds1_navoneel` | `Y159.JPG` | Tumor | Tumor | 0.6912 | No | 11118 | None | 0.5146 | 9524.2 | PASS |
| `ds1_navoneel` | `Y188.jpg` | Tumor | No Tumor | 0.2450 | Yes | 0 | None | 0.0000 | 254.4 | PASS |
| `ds1_navoneel` | `Y257.jpg` | Tumor | Tumor | 0.4744 | No | 18481 | None | 0.0000 | 10108.7 | PASS |
| `ds1_navoneel` | `Y31.jpg` | Tumor | Tumor | 0.7556 | No | 3128 | None | 0.4975 | 10281.5 | PASS |
| `ds1_navoneel` | `Y95.jpg` | Tumor | Tumor | 0.7132 | No | 926 | None | 0.0839 | 10328.0 | PASS |
| `ds1_navoneel` | `1 no.jpeg` | No Tumor | No Tumor | 0.2132 | Yes | 0 | None | — | 266.7 | PASS |
| `ds1_navoneel` | `44no.jpg` | No Tumor | No Tumor | 0.1622 | Yes | 0 | None | — | 234.1 | PASS |
| `ds1_navoneel` | `No19.jpg` | No Tumor | No Tumor | 0.2245 | Yes | 0 | None | — | 231.9 | PASS |
| `ds1_navoneel` | `no 98.jpg` | No Tumor | No Tumor | 0.1664 | Yes | 0 | None | — | 240.8 | PASS |
| `ds2_indk214` | `enh_1841.png` | Glioma | Glioma | 0.9245 | No | 6979 | None | 0.9069 | 8658.9 | PASS |
| `ds2_indk214` | `enh_2124.png` | Glioma | Glioma | 0.9396 | No | 6455 | None | 0.9569 | 9028.4 | PASS |
| `ds2_indk214` | `enh_2362.png` | Glioma | Glioma | 0.9348 | No | 1765 | None | 0.9232 | 9422.9 | PASS |
| `ds2_indk214` | `enh_100.png` | Meningioma | Meningioma | 0.9190 | No | 11026 | None | 0.7742 | 10140.9 | PASS |
| `ds2_indk214` | `enh_97.png` | Meningioma | Glioma | 0.9407 | No | 5776 | None | 0.7509 | 10030.8 | PASS |
| `ds2_indk214` | `enh_1025.png` | Pituitary | Pituitary | 0.8953 | No | 678 | None | 0.3422 | 10128.8 | PASS |
| `ds2_indk214` | `enh_999.png` | Pituitary | Pituitary | 0.9109 | No | 883 | None | 0.8482 | 10578.1 | PASS |
| `ds2_indk214` | `enh_Tr-noTr_0002.jpg` | No Tumor | No Tumor | 0.2190 | Yes | 0 | None | — | 266.7 | PASS |
| `ds2_indk214` | `enh_Tr-no_1141.jpg` | No Tumor | No Tumor | 0.2278 | Yes | 0 | None | — | 272.7 | PASS |
| `ds2_indk214` | `enh_Te-no_0398.jpg` | No Tumor | No Tumor | 0.2206 | Yes | 0 | None | — | 233.4 | PASS |
| `ds3_brisc2025` | `brisc2025_train_00009_gl_ax_t1.png` | Glioma | Glioma | 0.9995 | No | 3285 | None | 0.9474 | 10436.9 | PASS |
| `ds3_brisc2025` | `brisc2025_train_00708_gl_co_t1.png` | Glioma | Glioma | 0.9999 | No | 3417 | None | 0.5433 | 9431.0 | PASS |
| `ds3_brisc2025` | `brisc2025_test_00251_gl_sa_t1.png` | Glioma | Glioma | 0.9997 | No | 3868 | None | 0.5689 | 8839.1 | PASS |
| `ds3_brisc2025` | `brisc2025_train_01172_me_ax_t1.png` | Meningioma | Meningioma | 0.9981 | No | 6776 | None | 0.9303 | 9297.6 | PASS |
| `ds3_brisc2025` | `brisc2025_test_00545_me_sa_t1.png` | Meningioma | Meningioma | 1.0000 | No | 5342 | None | 0.9594 | 9638.5 | PASS |
| `ds3_brisc2025` | `brisc2025_train_03551_pi_ax_t1.png` | Pituitary | Meningioma | 0.9992 | No | 1306 | None | 0.8843 | 11105.6 | PASS |
| `ds3_brisc2025` | `brisc2025_test_01000_pi_sa_t1.png` | Pituitary | Pituitary | 1.0000 | No | 3636 | None | 0.9760 | 9815.2 | PASS |
| `ds3_brisc2025` | `brisc2025_train_02478_no_ax_t1.png` | No Tumor | No Tumor | 0.0035 | Yes | 0 | None | — | 231.8 | PASS |
| `ds3_brisc2025` | `brisc2025_train_03052_no_co_t1.png` | No Tumor | No Tumor | 0.0007 | Yes | 0 | None | — | 213.0 | PASS |
| `ds3_brisc2025` | `brisc2025_test_00699_no_sa_t1.png` | No Tumor | No Tumor | 0.0022 | Yes | 0 | None | — | 221.7 | PASS |
| `ds4_brats2020` | `volume_14_slice_57.png` | Glioma | Meningioma | 0.9997 | No | 3108 | 3108.00 | 0.8193 | 9021.5 | PASS |
| `ds4_brats2020` | `volume_49_slice_91.png` | Glioma | Pituitary | 0.9999 | No | 1457 | 1457.00 | 0.8353 | 8150.9 | PASS |
| `ds4_brats2020` | `volume_59_slice_59.png` | Glioma | Meningioma | 0.9990 | No | 1203 | 1203.00 | 0.5988 | 7828.3 | PASS |
| `ds4_brats2020` | `volume_89_slice_56.png` | Glioma | Meningioma | 0.9995 | No | 5141 | 5141.00 | 0.4944 | 8057.1 | PASS |
| `ds4_brats2020` | `volume_107_slice_87.png` | Glioma | Meningioma | 0.9998 | No | 1209 | 1209.00 | 0.8921 | 8094.8 | PASS |
| `ds4_brats2020` | `volume_150_slice_74.png` | Glioma | Pituitary | 0.9996 | No | 5996 | 5996.00 | 0.7530 | 8245.6 | PASS |
| `ds4_brats2020` | `volume_170_slice_60.png` | Glioma | Pituitary | 0.9996 | No | 2331 | 2331.00 | 0.8686 | 8069.2 | PASS |
| `ds4_brats2020` | `volume_14_slice_97.png` | No Tumor | Meningioma | 0.9968 | No | 1667 | 1667.00 | — | 8498.3 | PASS |
| `ds4_brats2020` | `volume_81_slice_43.png` | No Tumor | Pituitary | 0.9946 | No | 668 | 668.00 | — | 8082.6 | PASS |
| `ds4_brats2020` | `volume_152_slice_31.png` | No Tumor | Meningioma | 0.9937 | No | 755 | 755.00 | — | 8397.3 | PASS |
