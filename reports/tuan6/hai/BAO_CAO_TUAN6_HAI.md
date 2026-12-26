# BÁO CÁO TUẦN 6 — Phân tích Failure Cases trên 4 Bộ Dữ liệu MRI & Hướng phát triển Bilateral Symmetry Filtering

**Thành viên phụ trách:** Nguyễn Thanh Hải (`Nguyen_Thanh_Hai_tuan6`)  
**Phạm vi dữ liệu kiểm chứng:** Tổng hợp toàn bộ **`8.689` lát cắt kiểm thử End-to-End Tuần 5** trên cả 4 bộ dữ liệu (`DS1: Navoneel 253 ảnh / 40 mask chuẩn`, `DS2: indk214 1.361 ảnh / 329 seg + 2.000 ảnh no_tumor`, `DS3: BRISC 2025 900 ảnh`, `DS4: BraTS2020 6.175 lát cắt / 55 ca`).

---

## 1. Tổng hợp Phân bố Failure Cases trên 4 Bộ Dữ liệu

| Bộ Dữ liệu | Tổng mẫu kiểm thử | Tập phân vùng | Tổng ca lỗi | Bỏ sót u (`FN`) | Báo giả (`FP`) | `Mask Dice < 65%` | 1. U siêu nhỏ (`<1.5%`) | 2. Sát não thất / đường giữa & FP | 3. Sai lệch biên / nghi mờ nhiễu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DS1 Navoneel** | 253 | 40 | 39 | 7 | 19 | 16 | 3 (7.7%) | 23 (59.0%) | 13 (33.3%) |
| **DS2 indk214** | 1,361 | 329 | 67 | 2 | 3 | 62 | 27 (40.3%) | 39 (58.2%) | 35 (52.2%) |
| **DS3 BRISC2025** | 900 | 719 | 114 | 3 | 3 | 92 | 20 (17.5%) | 37 (32.5%) | 91 (79.8%) |
| **DS4 BraTS2020** | 6,175 | 3,373 | 1,446 | 189 | 82 | 486 | 617 (42.7%) | 1204 (83.3%) | 747 (51.7%) |

> **Quy ước đối chiếu với `eval/extract_failure_cases.py` (`reports/tuan6/BAO_CAO_TUAN6_QUYET.md`):** Bảng trên tính cột `Mask Dice < 65%` trên **toàn bộ mẫu phân vùng (All-Tumor, bao gồm cả ca `FN` bị phạt `Dice = 0`)**, dùng mẫu số **diện tích vùng não sau cắt sọ (`crop_box`)** để xác định u siêu nhỏ (`< 1.5%`) trên `DS2` (`27` ca lỗi), và áp ngưỡng **`HD95 > 40 px`** trên `DS3`. Trong khi đó, `eval/extract_failure_cases.py` thống kê `low_dice_lt65` riêng cho nhóm **Detected TP** (`DS1 = 13`, `DS3 = 89`, `DS4 = 297`, cộng lần lượt `3`, `3`, `189` ca `FN` sẽ khớp tuyệt đối `16`, `92`, `486`), dùng diện tích ảnh gốc `512×512` cho `DS2` (`42` ca) và ngưỡng `HD95 > 50 px` (`64` ca).


![Phân bố Failure Cases trên 4 bộ dữ liệu](../../../image/tuan6/hai/fig1_4datasets_failure_taxonomy.png)

---

## 2. Phân tích Sâu 3 Nhóm Failure Case Trọng tâm

### 2.1. Nhóm 1 — Khối u Siêu nhỏ (`Tiny Tumor`, `< 1.5%` diện tích não)

**Cơ chế gây lỗi:** Ảnh đầu vào Nhánh 1 (`ViT-LoRA`) bị co về `224×224` chia thành lưới patch `16×16 px` (`14×14` token). Một khối u `< 0.5%` diện tích não chỉ chiếm khoảng **`< 1` token**, làm suy giảm mạnh điểm chú ý Self-Attention → tăng tỷ lệ ngắt sớm nhầm (`FN`) ở các lát cắt cực biên (đỉnh/đáy khối u trên BraTS2020) và làm sai lệch hồi quy hộp (`Box IoU`), kéo theo `Mask Dice` sụt mạnh:

| Bộ Dữ liệu | Phân tầng kích thước | Số mẫu | Bỏ sót (`FN`) | `Box IoU` TB (%) | `Mask Dice` TB (%) | `HD95` TB (px) | Tỷ lệ lỗi (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| DS1 Navoneel | < 0.5% (Cực nhỏ) | 2 | 1 (50.0%) | — | **9.53%** | — | 100.0% |
| DS1 Navoneel | 0.5% – 1.5% (Siêu nhỏ) | 1 | 0 (0.0%) | — | **35.98%** | — | 100.0% |
| DS1 Navoneel | 1.5% – 5.0% (Trung bình) | 16 | 2 (12.5%) | — | **59.00%** | — | 43.75% |
| DS1 Navoneel | >= 5.0% (Lớn) | 21 | 0 (0.0%) | — | **65.15%** | — | 28.57% |
| DS2 indk214 | < 0.5% (Cực nhỏ) | 29 | 0 (0.0%) | 58.58% | **76.24%** | — | 10.34% |
| DS2 indk214 | 0.5% – 1.5% (Siêu nhỏ) | 112 | 0 (0.0%) | 63.59% | **76.15%** | — | 21.43% |
| DS2 indk214 | 1.5% – 5.0% (Trung bình) | 131 | 0 (0.0%) | 66.69% | **77.61%** | — | 19.08% |
| DS2 indk214 | >= 5.0% (Lớn) | 57 | 0 (0.0%) | 65.32% | **76.56%** | — | 17.54% |
| DS3 BRISC2025 | < 0.5% (Cực nhỏ) | 25 | 0 (0.0%) | 55.22% | **76.77%** | 20.41 | 20.0% |
| DS3 BRISC2025 | 0.5% – 1.5% (Siêu nhỏ) | 125 | 0 (0.0%) | 67.63% | **83.86%** | 13.23 | 12.0% |
| DS3 BRISC2025 | 1.5% – 5.0% (Trung bình) | 345 | 1 (0.29%) | 74.20% | **86.13%** | 13.98 | 9.57% |
| DS3 BRISC2025 | >= 5.0% (Lớn) | 224 | 2 (0.89%) | 71.58% | **81.15%** | 24.70 | 25.89% |
| DS4 BraTS2020 | < 0.5% (Cực nhỏ) | 438 | 166 (37.9%) | 26.95% | **37.03%** | 54.62 | 73.97% |
| DS4 BraTS2020 | 0.5% – 1.5% (Siêu nhỏ) | 701 | 22 (3.14%) | 62.25% | **76.29%** | 47.28 | 41.8% |
| DS4 BraTS2020 | 1.5% – 5.0% (Trung bình) | 1,765 | 1 (0.06%) | 79.40% | **89.61%** | 35.31 | 29.75% |
| DS4 BraTS2020 | >= 5.0% (Lớn) | 469 | 0 (0.0%) | 78.45% | **89.19%** | 64.89 | 47.33% |

- **Bằng chứng nổi bật:** Trên **`DS4 BraTS2020`**, nhóm `< 0.5%` (`438` lát biên) tụt xuống **`37.03%` Dice** (so với **`89.61%`** ở nhóm `1.5%–5%`); trên **`DS1 Navoneel-40`**, nhóm `< 1.5%` chỉ đạt **`18.34%` Dice** so với **`65.15%`** ở nhóm `>= 5%`; trên **`DS3 BRISC 2025`**, nhóm `< 0.5%` giảm xuống **`76.77%`** so với **`86.13%`** ở `1.5%–5%`.

### 2.2. Nhóm 2 — U sát Não thất / Đường giữa & Dương tính giả (`Periventricular & Symmetric FP`)

**Cơ chế gây lỗi:** Vùng quanh não thất bên và liềm não trung tâm chứa dịch não tủy (CSF), đám rối màng mạch tăng tín hiệu và các nếp vỏ đối xứng. Điều này gây 2 hệ quả ngược chiều:

1. **Trên lát cắt có u sát não thất / liềm não:** Cường độ dịch não tủy hoặc mạch máu sát đường giữa dễ gây nhiễu ranh giới khiến hộp/mask lan vào khoang não thất.

2. **Trên lát cắt lành (`no_tumor`):** Đám rối màng mạch hoặc cấu trúc đối xứng vùng yên bướm/liềm não đánh lừa Nhánh 1 vượt ngưỡng `τ = 0.35`, buộc MedSAM vẽ mask giả (`100%` ca vượt cổng sinh mask giả khác rỗng).

| Nhóm / Bộ Dữ liệu | Vùng vị trí | Số mẫu | `Box IoU` TB (%) | `Mask Dice` TB (%) | Tỷ lệ lỗi (%) |
|---|---|---:|---:|---:|---:|
| DS1 Navoneel | Vùng sát não thất / đường giữa | 11 | — | **62.47%** | 36.36% |
| DS1 Navoneel | Vùng bán cầu ngoại vi | 29 | — | **57.93%** | 41.38% |
| DS2 indk214 | Vùng sát não thất / đường giữa | 206 | 65.70% | **78.72%** | 17.48% |
| DS2 indk214 | Vùng bán cầu ngoại vi | 123 | 62.96% | **73.60%** | 21.14% |
| DS3 BRISC2025 | Vùng sát não thất / đường giữa | 287 | 72.59% | **84.90%** | 11.85% |
| DS3 BRISC2025 | Vùng bán cầu ngoại vi | 203 | 68.80% | **79.42%** | 25.12% |
| DS4 BraTS2020 | Vùng sát não thất / đường giữa | 2,647 | 69.12% | **80.14%** | 42.39% |
| DS4 BraTS2020 | Vùng bán cầu ngoại vi | 726 | 68.08% | **79.27%** | 33.33% |
| DS3 BRISC2025 Class | DS3-glioma (Sát não thất/giữa) | 46 | 60.44% | **70.63%** | 28.26% |
| DS3 BRISC2025 Class | DS3-glioma (Ngoại vi) | 101 | 55.43% | **66.29%** | 44.55% |
| DS3 BRISC2025 Class | DS3-meningioma (Sát não thất/giữa) | 63 | 67.85% | **80.60%** | 22.22% |
| DS3 BRISC2025 Class | DS3-meningioma (Ngoại vi) | 93 | 83.59% | **94.12%** | 4.3% |
| DS3 BRISC2025 Class | DS3-pituitary (Sát não thất/giữa) | 176 | 77.47% | **90.04%** | 3.98% |
| DS3 BRISC2025 Class | DS3-pituitary (Ngoại vi) | 11 | 67.14% | **78.60%** | 18.18% |

- **Phân tích lớp bị báo giả (`FP @ τ = 0.35`) trên tập `no_tumor`:**
  - `BRISC2025_Test`: **`3` ca FP** (`3/3` sinh mask giả khác rỗng) — phân bố nhãn Nhánh 1 dự đoán nhầm: `{'Glioma': 3}` (tập trung nhiều nhất ở **Glioma** (3)).
  - `Indk214_DS2_Test`: **`9` ca FP** (`9/9` sinh mask giả khác rỗng) — phân bố nhãn Nhánh 1 dự đoán nhầm: `{'No Tumor': 1, 'Glioma': 1, 'Meningioma': 5, 'Pituitary': 2}` (tập trung nhiều nhất ở **Meningioma** (5), **Pituitary** (2)).
  - `Indk214_DS2_All`: **`77` ca FP** (`77/77` sinh mask giả khác rỗng) — phân bố nhãn Nhánh 1 dự đoán nhầm: `{'No Tumor': 22, 'Meningioma': 39, 'Glioma': 1, 'Pituitary': 15}` (tập trung nhiều nhất ở **Meningioma** (39), **No Tumor** (22)).

![Định lượng u siêu nhỏ và tọa độ vùng đường giữa](../../../image/tuan6/hai/fig2_tiny_vs_midline_quantitative.png)

### 2.3. Nhóm 3 — Ảnh Nhiễu Chuyển Động / Mờ Ranh giới (`Motion Artifact & Blurred Boundary`)

**Cơ chế gây lỗi:** Chuyển động của bệnh nhân khi chụp MRI tạo hiệu ứng nhòe biên (motion blur) và bóng ma pha (phase-encoding ghosting). Trên dữ liệu khối u **Glioma** có ranh giới thâm nhiễm mờ, độ sắc nét gradient giảm khiến:

- Trên **`DS3 BRISC 2025`**, nhóm **Glioma** có tỷ lệ ca lỗi cao nhất (**`78 / 210 = 37.1%`**) so với Meningioma (`19 / 245 = 7.8%`) và Pituitary (`14 / 264 = 5.3%`); toàn tập ghi nhận `87` lát cắt có `HD95 > 40 px` và `12` ca dù hộp đạt `Box IoU >= 0.50` nhưng `Mask Dice < 65%`.

- Trên **`DS4 BraTS2020`**, có **`96` lát cắt** đạt `Box IoU >= 0.50` nhưng `Mask Dice` vẫn tụt dưới `65%` và `598` lát có `HD95_1024 > 60 px` do đường biên phù não/thâm nhiễm mờ.

---

## 3. Hướng Phát triển Đề xuất: Bộ lọc Đối xứng Bán cầu (`Bilateral Symmetry Filtering`)

Đã cài đặt mô-đun prototype hoàn chỉnh tại [symmetry_filter.py](../../../utils/symmetry_filter.py) với 4 bước xử lý:

1. **Ước lượng trục đối xứng dọc (`estimate_midline_axis`):** Tìm tâm $x_0$ và góc nghiêng đầu $\theta \in [-6^\circ, +6^\circ]$ tối ưu sai số đối xứng trong vùng nhu mô não.

2. **Tính bản đồ bất đối xứng (`compute_asymmetry_map`):** Căn thẳng trục giữa, lật ảnh $I_{\text{flip}}(x, y) = I_{\text{aligned}}(W - 1 - x, y)$, làm mịn Gaussian $\sigma = 2.0$ và tính $A(x,y) = |I_{\text{smooth}} - I_{\text{flip}}|$ chuẩn hóa theo dải nhu mô.

3. **Tái trọng số Saliency & Phát hiện FP đối xứng (`apply_bilateral_symmetry_filter`):** Phạt các vùng vừa có bất đối xứng mô học thấp vừa kích hoạt đối xứng hai bên (não thất bên, đám rối màng mạch, khe Sylvius), đồng thời áp dụng **`Midline Guard`** (`enable_midline_guard=True`) cho dải trung tâm yên bướm để tránh lọc nhầm khối u tuyến yên (Pituitary) vốn đối xứng tự nhiên qua trục $x = x_0$.

4. **Giới hạn kỹ thuật cần lưu ý trong nghiên cứu tiếp theo:** Cần tắt/giảm hệ số phạt khi khối u dạng *butterfly glioma* đối xứng qua thể chai hoặc trên ảnh lát cắt nghiêng dọc (Sagittal — nơi trục ngang là trước-sau chứ không phải trái-phải).

| Kịch bản kiểm nghiệm Prototype (`utils/symmetry_filter.py`) | Tương quan đối xứng toàn não | Bất đối xứng tại ROI | Suy giảm đỉnh saliency | Năng lượng giữ lại | Kết luận bộ lọc |
|---|---:|---:|---:|---:|---|
| Ca A: Não lành đối xứng (Vùng sáng não thất -> FP giả) | 1.000 | 0.000 | **85.7%** | 16.1% | Cảnh báo FP đối xứng (Dập tắt) |
| Ca B: U cạnh não thất (Lệch một bên bán cầu) | 0.319 | 1.000 | **4.1%** | 85.8% | Giữ khối u bất đối xứng |
| Ca C: U đường giữa (Tuyến yên -> Midline Guard) | 1.000 | 0.000 | **15.0%** | 63.8% | Bảo vệ Midline Guard |

![Demo Bilateral Symmetry Filtering](../../../image/tuan6/hai/fig3_bilateral_symmetry_concept_and_demo.png)

---

## 4. Kết quả Kiểm định Bổ sung trên Ảnh MRI Thật (Google Colab)

- Đã quét trực tiếp **295** ảnh MRI thật (chỉ số `Laplacian`, `Tenengrad`, `Motion Ghosting Ratio`) và đánh giá **`Bilateral Symmetry Filtering`** trên **113** ảnh ca lỗi/FP thật thuộc 4 bộ dữ liệu (`DS1–DS4`).
- Chi tiết xem tại [failure_real_mri_quality_metrics.csv](failure_real_mri_quality_metrics.csv) và [bilateral_symmetry_real_mri_eval.csv](bilateral_symmetry_real_mri_eval.csv).

| Bộ Dữ liệu | Nhóm mẫu ảnh thật | Số ảnh | `Laplacian Var` TB | `Ghosting Ratio` TB |
|---|---|---:|---:|---:|
| `DS1 Navoneel` | `CONTROL_OK` vs `BOUNDARY_CANDIDATE` | 20 vs 36 | `0.3707` → **`0.2663`** | `0.1180` → `0.1266` |
| `DS2 indk214` | `CONTROL_OK` vs `BOUNDARY_CANDIDATE` | 20 vs 40 | `0.3679` → **`0.4119`** | `0.2117` → `0.1823` |
| `DS3 BRISC2025` | `CONTROL_OK` vs `BOUNDARY_CANDIDATE` | 20 vs 40 | `0.0556` → **`0.1132`** | `0.0645` → `0.0904` |
| `DS4 BraTS2020` | `CONTROL_OK` vs `BOUNDARY_CANDIDATE` | 20 vs 40 | `0.2576` → **`0.1131`** | `0.0000` → `0.0000` |

- **Kết quả chạy thực tế `Bilateral Symmetry Filtering` trên `113` lát cắt thật:**
  - Trên **`97` ca `FP / No Tumor` thật:** độ suy giảm đỉnh kích hoạt trung bình đạt **`71.2%`** (`roi_mean_asymmetry = 0.187`), bắt cờ loại **`35 / 97` (`36.1%`) ca FP đối xứng giả**.
  - Trên **`16` ca u sát não thất / đường giữa thật:** mức suy giảm đỉnh trung bình còn **`42.2%`**, **`7 / 16` ca** được `Midline Guard` tự động bảo vệ (`3 / 16` ca bị gắn cờ ở lát cắt nghiêng/đối xứng qua đường giữa).
  - *Lưu ý hiệu chỉnh kỹ thuật:* Trên ảnh MRI thực tế đã tăng tương phản `CLAHE`, phương sai `Laplacian` nền nằm trong khoảng `0.05–0.51`, do đó ngưỡng nhận diện mờ/nhiễu tự động cần chuẩn hóa theo phân vị nội bộ từng bộ dữ liệu thay vì ngưỡng cứng.

![Lưới ảnh MRI thật 3 nhóm Failure Case](../../../image/tuan6/hai/fig4_real_mri_failure_grid_3categories.png)

---

## Tài nguyên & Lệnh Tái lập

- **Mã nguồn phân tích & Prototype:** [analyze_week6_failure_hai.py](../../../eval/analyze_week6_failure_hai.py), [symmetry_filter.py](../../../utils/symmetry_filter.py)

- **Unit tests:** [test_week6_hai_failure_symmetry.py](../../../tests/test_week6_hai_failure_symmetry.py)

- **Notebook Colab (tùy chọn quét ảnh MRI thật):** [Week6_FailureCase_4Datasets_BilateralSymmetry_Hai_Colab.ipynb](../../../notebooks/Week6_FailureCase_4Datasets_BilateralSymmetry_Hai_Colab.ipynb)

- **Bảng CSV/JSON:** [failure_4datasets_taxonomy.csv](failure_4datasets_taxonomy.csv), [failure_tumor_size_stratification.csv](failure_tumor_size_stratification.csv), [failure_spatial_midline_analysis.csv](failure_spatial_midline_analysis.csv), [failure_top_cases_by_category.csv](failure_top_cases_by_category.csv), [week6_failure_summary.json](week6_failure_summary.json)

```bash

python -m unittest tests.test_week6_hai_failure_symmetry -v

python -m eval.analyze_week6_failure_hai

```
