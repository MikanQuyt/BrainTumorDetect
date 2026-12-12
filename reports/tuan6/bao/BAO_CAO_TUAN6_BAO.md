# Báo cáo Tuần 6 — Tổng hợp so sánh định lượng 3 phương pháp: SAM gốc, MedSAM và ViTSAM+LoRA

**Thành viên thực hiện:** Lâm Gia Bảo  
**Nhánh làm việc:** `Lam_Gia_Bao_tuan6` (phân nhánh từ `dev`)  
**Mã nguồn tái lập:** [eval/build_week6_3methods_bao.py](../../../eval/build_week6_3methods_bao.py) · [tests/test_week6_bao_comparison.py](../../../tests/test_week6_bao_comparison.py)

---

## 1. Phạm vi và quy ước đối sánh

Báo cáo tổng hợp toàn bộ kết quả thực nghiệm từ Tuần 2 đến Tuần 5 trên cả 4 bộ dữ liệu MRI não (`DS1: Navoneel`, `DS2: indk214`, `DS3: BRISC 2025`, `DS4: BraTS2020`) nhằm so sánh định lượng trực tiếp 3 phương pháp:

1. **SAM gốc (`sam_vit_b_01ec64.pth`, ViT-B):** Đánh giá ở hai chế độ — *Everything Mode* không cần gợi ý (chứng minh mức độ nhiễu giải phẫu trên DS1, DS3) và *Zero-shot Oracle GT Box* dùng hộp chuẩn từ nhãn gốc (DS2, DS4).
2. **MedSAM (`medsam_vit_b.pth`, ViT-B):** Mô hình nền tảng y khoa suy luận *Zero-shot* với *Oracle GT Box* (DS2, DS3, DS4) và đối chứng *Auto-Box* khi nhận hộp do ViT tự sinh trên DS2.
3. **ViTSAM+LoRA (hệ thống hai nhánh nối tiếp của nhóm):** Gồm Nhánh 1 (`ViT-LoRA r=8` + `ViTDetBoxHead` + cổng ngắt sớm `Early Exit`) và Nhánh 2 (`MedSAM-LoRA r=8` + tinh chỉnh toàn bộ `Mask Decoder`). Kết quả được tách rõ thành hai mốc:
   - **Mốc cận trên (`Oracle Box`, Tuần 4):** Đo riêng chất lượng thích nghi miền của `MedSAM-LoRA` khi loại bỏ sai số định vị hộp.
   - **Mốc tự động hoàn toàn (`End-to-End`, Tuần 5):** Toàn bộ quá trình từ ảnh MRI đầu vào đến sàng lọc có u/không u, sinh hộp tự động, phân vùng và hậu xử lý, không có thao tác vẽ hộp của bác sĩ.

**Quy ước đo lường:** Toàn bộ bảng số liệu trong báo cáo được trích xuất tự động từ tệp JSON/CSV gốc bằng `eval/build_week6_3methods_bao.py`. Đơn vị `HD95` được ghi rõ theo từng tập: pixel trên ảnh đã cắt sọ gốc với `DS2`, pixel trên lưới `1024×1024` với `DS3` và `DS4` (kèm quy đổi `mm` ở lưới gốc `240×240` trên `DS4`). Với `DS2`, nhóm đã khớp 1–1 đúng `329/329` ảnh test giữa log Tuần 2 và Tuần 4 để so sánh cùng tập mẫu thay vì chỉ đối chiếu chéo với toàn tập `2.192` ảnh.

---

## 2. Bảng tổng hợp định lượng 3 phương pháp trên 4 bộ dữ liệu

Số liệu đầy đủ lưu tại [table1_3methods_overall_4datasets.csv](table1_3methods_overall_4datasets.csv) và trực quan hóa ở Hình 1.

| Bộ dữ liệu | Phương pháp | Phạm vi đánh giá | Cơ chế Prompt | Acc (%) | Recall (%) | Spec (%) | Mask Dice (%) | Mask IoU (%) | HD95 ↓ (px) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DS1: Navoneel** | 1. SAM gốc (Everything Mode) | 25 ảnh DS1 (50 ảnh chung) | Không Prompt | — | — | — | — | — | — |
| **DS1: Navoneel** | 3. ViTSAM+LoRA (End-to-End, 5-Fold OOF) | 253 cls; 40 seg (Navoneel-40) | Tự động giám sát yếu (Rollout+LayerCAM) | 89,72 | 95,48 | 80,61 | 59,18 | 48,70 | — |
| **DS2: indk214** | 1. SAM gốc (Zero-shot) | 329 test khớp mẫu *(2.192 toàn tập)* | Oracle GT Box | — | — | — | 84,46 *(84,79)* | 74,68 *(75,08)* | — |
| **DS2: indk214** | 2. MedSAM (Zero-shot Oracle) | 329 test khớp mẫu *(2.192 toàn tập)* | Oracle GT Box (0% pad) | — | — | — | 84,21 *(84,51)* | 73,92 *(74,34)* | 11,81 |
| **DS2: indk214** | 2. MedSAM (Zero-shot Auto-Box) | 329 test seg | Auto ViTDetBoxHead | — | — | — | 72,41 | 61,19 | 24,03 |
| **DS2: indk214** | 3a. **ViTSAM+LoRA (Oracle, Tuần 4)** | 329 test seg | Oracle GT Box (0% pad) | — | — | — | **92,51** | **86,34** | **6,02** |
| **DS2: indk214** | 3b. **ViTSAM+LoRA (End-to-End, Tuần 5)** | 1.361 test (1.032 cls + 329 seg) | Tự động 100% (τ=0,40) | **98,35** | **99,81** | **98,95** | **76,81** *(77,25 W4)* | **66,62** | **21,58** |
| **DS3: BRISC 2025** | 1. SAM gốc (Everything Mode) | 25 ảnh BRISC (18 có GT) | Không Prompt | — | — | — | 43,61 | — | — |
| **DS3: BRISC 2025** | 2. MedSAM (Zero-shot Oracle) | 719 test seg | Oracle GT Box | — | — | — | 88,54 | 80,60 | 21,51 |
| **DS3: BRISC 2025** | 3a. **ViTSAM+LoRA (Oracle, Tuần 4)** | 719 test seg | Oracle GT Box (Box-only) | — | — | — | **93,94** | **88,92** | **12,50** |
| **DS3: BRISC 2025** | 3b. **ViTSAM+LoRA (End-to-End, Tuần 5)** | 900 test (719 u + 181 lành) | Tự động 100% (Box, τ=0,35) | **98,00** | **99,58** | **98,34** | **83,86** *(84,21 TP)* | **76,80** | **17,40** |
| **DS4: BraTS2020** | 1. SAM gốc (Zero-shot, Case-level) | 55 ca val (3.313 lát) | Oracle GT Box | — | — | — | 77,74 | 67,05 | — |
| **DS4: BraTS2020** | 2. MedSAM (Zero-shot, Case-level) | 55 ca test (3.373 lát) | Oracle GT Box | — | — | — | 76,64 | 65,30 | 39,99 |
| **DS4: BraTS2020** | 3a. **ViTSAM+LoRA (Oracle, Case-level)** | 55 ca test (3.373 lát) | Oracle GT Box | — | — | — | **89,46** | **82,09** | **21,28** |
| **DS4: BraTS2020** | 3b. **ViTSAM+LoRA (E2E TP, Case-level)** | 6.175 test (3.184 TP / 55 ca) | Tự động 100% (Box, τ=0,35) | **95,61** | **94,40** | **97,07** | **84,16** | **75,46** | **44,12** *(10,00 mm)* |
| **DS4: BraTS2020** | 3b. **ViTSAM+LoRA (E2E All, phạt FN)** | 6.175 test (3.373 u + 2.802 lành) | Tự động 100% (Box, τ=0,35) | **95,61** | **94,40** | **97,07** | **79,80** | **71,63** | **44,12** *(10,06 mm)* |

![Đối sánh định lượng 3 phương pháp trên DS2, DS3 và DS4](../../../image/tuan6/bao/fig1_3methods_overall_dice_iou_hd95.png)

### Nhận xét trọng tâm từ Bảng 1

1. **SAM gốc không thể dùng độc lập trong luồng MRI tự động:** Ở chế độ *Everything Mode* không có gợi ý, SAM sinh trung bình `4,16` mặt nạ/ảnh (DS1: `3,24`; DS3: `5,08`), trong đó `54,52%` là mặt nạ diện tích lớn bao trùm viền xương sọ, não thất và bán cầu não lành (mặt nạ lớn nhất chiếm trung bình `50,29%`, cực đại `84,56%` ảnh). Trên `18` lát cắt BRISC có nhãn chuẩn, `89,77%` mặt nạ nằm ngoài khối u và ngay cả khi chọn mặt nạ khớp nhất theo nhãn chuẩn, Dice trung bình chỉ đạt `43,61%`. Khi được cấp hộp chuẩn (`Oracle Box`), SAM gốc tăng lên `84,46%` (DS2) và `77,74%` (DS4), nhưng vẫn hoàn toàn phụ thuộc vào thao tác khoanh vùng thủ công.
2. **MedSAM Zero-shot không tạo cách biệt rõ so với SAM gốc khi chưa tinh chỉnh theo miền MRI cụ thể:** Ở cùng điều kiện `Oracle Box`, MedSAM gần như tương đương SAM gốc trên toàn tập: `84,21%` so với `84,46%` trên `329` ảnh test DS2 (`84,51%` vs `84,79%` trên `2.192` ảnh) và `78,22%` so với `77,74%` trên `55` ca val DS4 (`p = 0,669`). Phân tầng dữ liệu ở Tuần 2 cho thấy MedSAM chỉ nhỉnh hơn SAM khoảng `+1,8%` Dice trên nhóm khối u biên mờ nhất (`T1`: `75,72%` vs `73,91%` trên DS4; `81,59%` vs `79,76%` trên DS2) và `+1,9%` đến `+2,3%` trên khối u kích thước lớn, nhưng lại kém hơn `-2,3%` đến `-3,3%` ở u nhỏ hoặc biên nét. Hơn nữa, MedSAM không có khả năng phân loại bệnh hay từ chối lát cắt não lành.
3. **ViTSAM+LoRA tạo bước nhảy rõ rệt ở cả độ chính xác phân vùng lẫn khả năng tự động hóa:**
   - Khi cùng dùng `Oracle Box`, tinh chỉnh `LoRA (r=8)` + `Mask Decoder` nâng Mask Dice lên `92,51%` trên DS2 (`+8,31%` so với MedSAM, `+8,06%` so với SAM gốc), `93,94%` trên DS3 (`+5,41%` so với MedSAM) và `89,46%` trên DS4 (`+12,82%` so với MedSAM). Sai số đường biên `HD95` giảm đồng loạt từ `41,9%` đến `49,1%` trên cả 3 tập.
   - Khi bỏ hoàn toàn hộp thủ công để chạy `End-to-End` tự động 100%, hệ thống đồng thời thực hiện phân loại/sàng lọc (`95,61%–98,35%` Accuracy; `94,40%–99,81%` Recall; `97,07%–98,95%` Specificity trên DS2–DS4). Đáng chú ý, trên **DS4 BraTS2020**, bản chạy tự động 100% vẫn vượt `MedSAM Zero-shot + Oracle Box` (`84,16%` nhóm TP và `79,80%` toàn tập có phạt FN so với `76,64%`). Trên **DS3 BRISC 2025**, sai số biên `HD95` của bản End-to-End (`17,40 px`) thấp hơn cả `MedSAM Zero-shot` dùng hộp chuẩn (`21,51 px`). Trên **DS2 indk214**, khi cấp cùng hộp tự sinh từ ViT, `MedSAM-LoRA` vượt `MedSAM Zero-shot` `+4,85%` Dice (`77,25%` vs `72,41%`) và giảm `HD95` từ `24,03 px` xuống `21,58 px`.
   - Riêng trên **DS1 Navoneel**, tập dữ liệu gốc hoàn toàn không có nhãn mask hay bounding box; hệ thống dùng cơ chế giám sát yếu (`Attention Rollout + LayerCAM`) ghép với adapter `MedSAM-LoRA` học từ DS2, đạt `89,72%` Accuracy, `95,48%` Recall trên `253` ảnh và `59,18%` Mean Dice (Median `70,25%`) trên `40` ảnh đối chiếu `Navoneel-40`.

---

## 3. Kiểm định thống kê ghép cặp trên cùng tập mẫu

Để loại trừ ảnh hưởng của khác biệt tập mẫu khi so sánh, bảng dưới tổng hợp kiểm định Wilcoxon ghép cặp (`two-sided`) và tỷ lệ thắng trực tiếp trên từng cặp ảnh/ca bệnh giống hệt nhau (trích từ [table3_paired_statistics_and_deltas.csv](table3_paired_statistics_and_deltas.csv)).

| Bộ dữ liệu | Cặp so sánh (cùng mẫu đánh giá) | Chỉ số | Số mẫu ghép cặp | Baseline | ViTSAM+LoRA | Chênh lệch (Δ) | Tỷ lệ thắng (%) | Wilcoxon p-value |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DS2: indk214** | LoRA (Oracle) vs SAM gốc (Oracle) | Mask Dice (%) | 329 ảnh | 84,46 | **92,51** | **+8,06** | 90,58 | `2,35e-50` |
| **DS2: indk214** | LoRA (Oracle) vs MedSAM (Oracle) | Mask Dice (%) | 329 ảnh | 84,21 | **92,51** | **+8,31** | 87,23 | `6,83e-48` |
| **DS2: indk214** | LoRA (Oracle) vs MedSAM (Oracle) | HD95 ↓ (px) | 329 ảnh | 11,81 | **6,02** | **-5,79** | 82,67 | `3,02e-42` |
| **DS2: indk214** | LoRA (Auto-Box) vs MedSAM (Auto-Box) | Mask Dice (%) | 329 ảnh | 72,41 | **77,25** | **+4,85** | 69,91 | `9,15e-19` |
| **DS2: indk214** | LoRA (Auto-Box) vs MedSAM (Auto-Box) | HD95 ↓ (px) | 329 ảnh | 24,03 | **21,58** | **-2,46** | 63,83 | `1,29e-08` |
| **DS3: BRISC 2025** | LoRA (Oracle) vs MedSAM (Oracle) | Mask Dice (%) | 719 ảnh | 88,54 | **93,94** | **+5,41** | 95,83 | `8,96e-107` |
| **DS3: BRISC 2025** | LoRA (Oracle) vs MedSAM (Oracle) | HD95 ↓ (px @1024) | 719 ảnh | 21,51 | **12,50** | **-9,01** | 86,65 | `9,80e-85` |
| **DS4: BraTS2020** | LoRA (Oracle) vs MedSAM (Oracle) | Mask Dice (%) | 55 ca | 76,64 | **89,46** | **+12,82** | **100,00** | `1,11e-10` |
| **DS4: BraTS2020** | LoRA (Oracle) vs MedSAM (Oracle) | HD95 ↓ (px @1024) | 55 ca | 39,99 | **21,28** | **-18,71** | **98,18** | `1,17e-10` |

Tất cả `9/9` phép kiểm định ghép cặp đều có `p < 10^-7`, cho thấy mức cải thiện không xuất phát từ dao động ngẫu nhiên. Điểm đáng chú ý là mức tăng mạnh nhất nằm ở **DS4 BraTS2020** (`+12,82%` Dice, thắng `55/55` ca, giảm `18,71 px` HD95): ảnh đầu vào là tổ hợp 3 chuỗi xung `[FLAIR, T1ce, T2]` khác biệt rõ so với phân phối ảnh xám đơn kênh mà MedSAM gốc từng học, nên nhánh LoRA phát huy tác dụng thích nghi miền mạnh nhất tại đây. Bên cạnh đó, phép thử nhiễu hộp `±15 px` trên `719` ảnh DS3 cho thấy `MedSAM-LoRA` chỉ giảm `0,91%` Dice (`93,94% → 93,03%`), xác nhận chiến lược huấn luyện `Box Jittering ±10 px` giúp bộ giải mã bớt nhạy cảm với sai số hộp nhỏ.

---

## 4. Phân tích theo nhóm khối u và khoảng cách định vị (Oracle → End-to-End)

Số liệu chi tiết theo từng loại u lưu tại [table2_3methods_per_class.csv](table2_3methods_per_class.csv) và biểu diễn tại Hình 2.

| Bộ dữ liệu | Nhóm khối u | Số mẫu | SAM gốc Dice (%) | MedSAM Oracle Dice (%) | LoRA Oracle Dice (%) | ΔDice (LoRA − MedSAM) | LoRA Oracle HD95 (px) | LoRA E2E Dice (%) | LoRA E2E HD95 (px) | Khoảng cách Oracle → E2E |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DS2: indk214** | Glioma | 83 | 83,57 | 84,24 | **92,69** | +8,45 | 6,17 | 70,71 | 26,14 | -21,98% |
| **DS2: indk214** | Meningioma | 107 | 79,94 | 80,28 | **92,13** | +11,85 | 7,95 | 73,02 | 30,60 | -19,11% |
| **DS2: indk214** | Pituitary | 139 | 88,47 | 87,21 | **92,71** | +5,49 | 4,43 | 83,37 | 11,91 | -9,34% |
| **DS3: BRISC 2025** | Glioma | 210 | 32,58* | 84,16 | **91,33** | +7,17 | 18,92 | 69,04 | 34,02 | -22,29% |
| **DS3: BRISC 2025** | Meningioma | 245 | 80,32* | 92,65 | **95,93** | +3,28 | 10,56 | 90,31 | 10,93 | -5,62% |
| **DS3: BRISC 2025** | Pituitary | 264 | 17,93* | 88,20 | **94,18** | +5,98 | 9,21 | 89,65 | 10,10 | -4,53% |
| **DS4: BraTS2020** | Glioma WT (Đa xung) | 55 ca | 77,74 | 76,64 | **89,46** | +12,82 | 21,28 | 84,16 | 44,12 | -5,30% |

*\*Ghi chú: Cột SAM gốc trên DS3 là Best-Mask Dice ở chế độ Everything Mode trên tập đối chứng 18 ảnh có GT (`6` ảnh/lớp).*

![Phân tích theo nhóm khối u và khoảng cách định vị](../../../image/tuan6/bao/fig2_per_class_and_localization_gap.png)

Hai quy luật chính rút ra từ Bảng 3 và Hình 2:

- **Ở mức `Oracle Box`, LoRA thu hẹp khoảng cách giữa các loại u khó và dễ:** Trước khi tinh chỉnh, `Meningioma` trên DS2 (`80,28%`) và `Glioma` trên DS3/DS4 (`84,16%` và `76,64%`) tụt lại khá xa so với `Pituitary`. Sau khi gắn LoRA, cả 3 lớp trên DS2 đều vượt `92%` (`92,13%–92,71%`) và trên DS3 đều vượt `91%` (`91,33%–95,93%`).
- **Nút thắt lớn nhất ở chế độ `End-to-End` không còn nằm ở bộ phân vùng mà chuyển sang độ chính xác của hộp định vị Nhánh 1 (`ViTDetBoxHead`):** Hệ số tương quan Pearson giữa `Box IoU` tự động và `Mask Dice` trên các lát phát hiện đúng (`Detected TP`) rất cao ở cả 3 tập: `r = 0,94` trên DS2 (`Mean Box IoU = 64,68%`), `r = 0,86` trên DS3 (`71,88%`) và `r = 0,76` trên DS4 (`72,98%`).
  - Với khối u có ranh giới rõ và vị trí tập trung như `Pituitary` và `Meningioma` trên DS3, khoảng cách `Oracle → E2E` chỉ còn `-4,53%` và `-5,62%` (`E2E Dice` đạt `89,65%` và `90,31%`).
  - Ngược lại, `Glioma` có dạng thâm nhiễm lan tỏa, biên mờ và vị trí phân bố rộng khiến hộp dự đoán từ ảnh `224×224` dễ ôm thiếu rìa phù nề, kéo khoảng cách `Oracle → E2E` lên `-21,98%` (DS2) và `-22,29%` (DS3).
  - Trên DS4 BraTS2020, việc ghép đủ 3 xung `[FLAIR, T1ce, T2]` làm nổi bật rõ toàn bộ vùng `Whole Tumor`, giúp `Box IoU` nhóm TP đạt `72,98%` (`IoU@0,50 = 88,51%`) và giữ khoảng cách `Oracle → E2E` ở mức thấp (`-5,30%` trên TP; `-9,66%` nếu tính cả `189` lát `FN` cực biên đỉnh/đáy khối u).

---

## 5. Sàng lọc khối u và kiểm soát dương tính giả trên ảnh não lành

Trên dữ liệu lâm sàng thực tế, phần lớn lát cắt trong một ca chụp MRI không chứa khối u. Bảng 4 (nguồn [table4_screening_fp_and_early_exit.csv](table4_screening_fp_and_early_exit.csv)) so sánh hành vi của 3 phương pháp trên nhóm ảnh không u.

| Bộ dữ liệu | Phương pháp & Cơ chế cổng lọc | Quy mô kiểm thử | Tumor Recall (%) | Specificity (%) | Tỷ lệ báo giả FPR ↓ (%) | Tỷ lệ ngắt sớm (%) | Ghi chú thực nghiệm |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **DS1 + DS3** | SAM gốc (Everything Mode) | 50 ảnh (18 GT) | — | 10,23 | **89,77** | 0,00 | 89,77% mask rơi vào sọ, não thất, nhu mô lành |
| **DS3: BRISC 2025** | MedSAM / Tắt Early Exit (`τ=0,0`) | 50 ảnh `no_tumor` | — | 0,00 | **100,00** | 0,00 | 50/50 ảnh lành sinh mask giả (TB 1.867,7 px; 388,8 ms) |
| **DS2: indk214** | MedSAM / Tắt Early Exit (`τ=0,0`) | 50 ảnh `no_tumor` | — | 0,00 | **100,00** | 0,00 | 50/50 ảnh lành sinh mask giả (TB 1.116,1 px; 365,8 ms) |
| **DS1: Navoneel** | ViTSAM+LoRA + Early Exit (5-Fold OOF) | 253 (98 lành) | 95,48 | 80,61 | 19,39 | 33,99 | Ngắt sớm 86/253 ảnh; tập rất nhỏ và không đồng nhất nguồn |
| **DS2: indk214** | ViTSAM+LoRA + Early Exit (`τ=0,40`) | 1.361 (285 lành) | **99,81** | **98,95** | **1,05** | 20,87 | Chỉ 3/285 ảnh lành báo giả; kiểm thử chéo 2.000 ảnh lành DS2 đạt FPR 3,85% (`τ=0,35`) / 2,75% (`τ=0,50`) |
| **DS3: BRISC 2025** | ViTSAM+LoRA + Early Exit (`τ=0,35`) | 900 (181 lành) | **99,58** | **98,34** | **1,66** | 20,11 | Ngắt sớm đúng 178/181 ảnh lành; độ trễ TB 27,8 ms (nhanh hơn 14× No Gate) |
| **DS4: BraTS2020** | ViTSAM+LoRA + Early Exit (`τ=0,35`) | 6.175 (2.802 lành) | 94,40 | **97,07** | **2,93** | **47,11** | Loại sớm 2.909/6.175 lát trước Stage 2; phát hiện 55/55 ca bệnh (100%) |

Khi tắt cổng `Early Exit` (`τ = 0,0`), mọi bộ giải mã dựa trên hộp đều buộc phải phân vùng một vùng foreground bên trong hộp đầu vào, dẫn tới `100%` ảnh não lành bị vẽ mặt nạ giả (`50/50` ảnh trên cả DS2 và DS3). Cổng lọc `ViT-LoRA` giải quyết trực tiếp bài toán này: giảm `FPR` từ `100%` xuống còn `1,05%` (DS2), `1,66%` (DS3) và `2,93%` (DS4), đồng thời cắt bỏ hoàn toàn chi phí chạy `Image Encoder 1024×1024` trên `47,11%` số lát cắt của BraTS2020.

---

## 6. So sánh tham số, dung lượng lưu trữ và hiệu năng phần cứng (FP32 vs FP16)

Bảng 5 (nguồn [table5_efficiency_params_hardware_fp16.csv](table5_efficiency_params_hardware_fp16.csv)) đối chiếu chi phí tham số và hiệu năng suy luận đo trên VGA 8 GB VRAM (cấu hình đo thực tế ở Tuần 5: `RTX 4060 Laptop 8 GB`, PyTorch `2.11+cu128`).

| Phương pháp / Cấu hình suy luận | Độ chính xác | Tổng tham số | Tham số huấn luyện (%) | Dung lượng tệp lưu (MB) | Peak VRAM (MB) | Độ trễ (ms/lát) | Quét 1 ca 3D (155 lát) | Khả năng tự động hóa |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1. SAM gốc (ViT-B, Zero-shot) | FP32 / FP16 | 93.735.472 | 0 (0,00%) | 357,67 | — | 185,37* | 28,73s* | Không (bắt buộc vẽ hộp; Everything Mode 17,82 s/ảnh) |
| 2. MedSAM (ViT-B, Zero-shot) | FP32 / FP16 | 93.735.472 | 0 (0,00%) | 357,67 | — | 185,37* | 28,73s* | Không (chỉ phân vùng, không phân loại/ngắt sớm) |
| 3a. ViTSAM+LoRA — FP32 Baseline (Lát có u) | FP32 | 180.627.703 | 5.151.915 (2,85%) | **19,73** *(adapter)* | 3.101,33 | 399,18 | 61,87s | Tự động 100% (S1 + S2 + hậu xử lý) |
| 3b. ViTSAM+LoRA — AMP FP16 (Lát có u) | AMP FP16 | 180.627.703 | 5.151.915 (2,85%) | **19,73** | 1.919,34 | 321,71 | 49,87s | Tự động 100% (`-38,1%` VRAM vs FP32) |
| 3c. ViTSAM+LoRA — Pure FP16 + Merged LoRA | FP16 Weights | 180.332.791 | 5.151.915 (2,85%) | **19,73** | **1.595,20** | 342,88 | 53,15s | Tự động 100% (`-48,56%` VRAM; Static 381 MB) |
| 3d. ViTSAM+LoRA — FP16 Clinical Mix | AMP FP16 | 180.332.791 | 5.151.915 (2,85%) | **19,73** | 1.919,34 | **212,53** | **32,94s** | Tự động 100% (4,71 FPS; nhanh gấp 1,88× FP32) |
| 3e. ViTSAM+LoRA — FP16 Early Exit (Lát lành) | AMP FP16 | 86.597.319 | 798.663 (0,92%) | 3,07 | **698,18** | **44,55** | **6,90s** | Ngắt sớm ngay sau Nhánh 1 (22,45 FPS) |
| 3f. ViTSAM+LoRA — FP16 + Embedding Cache Hit | AMP FP16 | 180.332.791 | 5.151.915 (2,85%) | **19,73** | 1.919,34 | **197,03** | **30,54s** | Tái nhắc tương tác (bỏ qua Stage 2 Encoder) |

*\*Ghi chú: Độ trễ `185,37 ms/lát` của SAM gốc và MedSAM (ViT-B) được ước lượng quy chuẩn cùng phần cứng từ tổng hai khâu `Stage 2 Encode (161,75 ms) + Decode (23,62 ms)` ở chế độ FP16 đã gộp LoRA (cùng hệt đồ thị tính toán ViT-B 93,74M tham số), chưa tính thời gian bác sĩ thao tác vẽ hộp thủ công.*

![Kiểm soát báo giả Early Exit và hiệu năng triển khai FP16](../../../image/tuan6/bao/fig3_screening_fp_and_hardware_efficiency.png)

Các điểm chính về hiệu quả tài nguyên:

- **Chi phí tham số và lưu trữ thấp:** Toàn bộ hệ thống hai nhánh có `180,63 triệu` tham số, nhưng chỉ cần huấn luyện `5,15 triệu` tham số (`2,85%`), trong đó riêng các ma trận LoRA hai nhánh chỉ chiếm `589.824` tham số (`0,33%`). Khi triển khai đa bệnh viện hoặc nhiều chuỗi xung, nhóm chỉ cần đổi tệp adapter `19,73 MB` (`3,07 MB` Stage 1 + `16,66 MB` Stage 2) thay vì nhân bản hai bản backbone đầy đủ hơn `689 MB` (hay `357,67 MB` cho riêng mỗi bản sao MedSAM).
- **Chạy gọn trên VGA phổ thông 8 GB VRAM mà không giảm độ chính xác:** Suy luận `Pure FP16 (.half() + Merged LoRA)` cắt `48,56%` Peak VRAM so với FP32 (`3.101 MB → 1.595 MB`), chỉ dùng dưới `20%` dung lượng VGA 8 GB. Sai lệch số học giữa FP16 và FP32 rất nhỏ (`|ΔDice| trung bình = 0,000845`).
- **Lợi ích tốc độ thực tế của `Early Exit`:** Trên phân phối ca chụp hỗn hợp có cả lát u và lát lành (`FP16 Clinical Mix`), thời gian quét trung bình hạ xuống `212,53 ms/lát` (`32,94 giây` cho trọn 1 ca 3D `155` lát), nhanh gần gấp đôi so với `FP32 Baseline` (`61,87 giây`). Nếu xét riêng khâu `Stage 2 Encode`, đây vẫn là thành phần chiếm tỷ trọng thời gian cao nhất trên lát có u (`46,0%`, `161,75 ms`), theo sau là hậu xử lý hình thái học CPU (`23,4%`, `82,19 ms`).

---

## 7. Ghi nhận đối chiếu số liệu và giới hạn thực nghiệm

1. **Đối chiếu với `reports/tuan6/master_3methods_baseline_table.csv`:** Toàn bộ số liệu trên DS1, DS3 và DS4 khớp hoàn toàn với bảng tổng kiểm toán của nhóm trưởng. Riêng dòng `DS2 — 3a. ViTSAM+LoRA (Oracle, Tuần 4)`, hàm `_find_huy("lora", "oracle", 0.0)` trong `eval/audit_week6_consistency.py` không khớp khóa `"oracle_gt"` của `evaluation_summary.json` nên rơi vào giá trị dự phòng (`IoU = 86,44%`, `HD95 = 10,67 px`). Báo cáo này sử dụng số liệu gốc trích trực tiếp từ [evaluation_summary.json](../../tuan4/medsam_lora_huy/results/evaluation_summary.json) (`Dice = 92,51%`, `IoU = 86,34%`, `HD95 = 6,02 px`), khớp chính xác với báo cáo Tuần 4 của Thái Văn Huy. Ngoài ra, trên cột `MedSAM Zero-shot` của DS2, `HD95 = 11,81 px` là mức dùng `Oracle GT Box`, còn `24,03 px` là mức dùng `Auto-Box`; báo cáo đã tách thành hai dòng riêng để tránh lẫn điều kiện prompt.
2. **Sự khác nhau về đơn vị đo và tập chia giữa các bộ dữ liệu:**
   - `HD95` trên DS2 tính theo pixel của ảnh crop gốc (~300–450 px), trong khi DS3 và DS4 tính trên lưới `1024×1024`; do đó chỉ so sánh `HD95` giữa các phương pháp **trong cùng một bộ dữ liệu**, không so trực tiếp giá trị `px` giữa DS2 với DS3/DS4.
   - Trên DS4 BraTS2020, mốc `SAM gốc` (`77,74%`) được đo ở Tuần 2 trên `55` ca `val`, còn `MedSAM Zero-shot` và `ViTSAM+LoRA` đo trên `55` ca `test`; đối chứng cùng tập `val` cho thấy SAM và MedSAM gần như tương đương (`77,74%` vs `78,22%`, `p = 0,669`).
   - Trên DS3 BRISC 2025, `SAM gốc` được đánh giá ở chế độ `Everything Mode` không prompt (`18` ảnh có GT) thay vì `Oracle Box`, do mục tiêu ở Tuần 2 là chứng minh lỗi bắt nhầm hộp sọ và mô lành khi thiếu bộ định vị.
3. **Hướng cải thiện mở rộng:** Vì khoảng cách `Oracle → End-to-End` chủ yếu đến từ sai số hộp định vị của Nhánh 1 trên khối u `Glioma` biên mờ và khối u siêu nhỏ (`< 1,5%` diện tích ảnh), các cải tiến ưu tiên tiếp theo gồm nâng độ phân giải đầu vào của Nhánh 1 (hoặc dùng đặc trưng đa tỷ lệ cho `BoxHead`) và kết hợp lọc đối xứng hai bán cầu não (*Bilateral Symmetry Filtering*) để giảm thêm dương tính giả vùng sát não thất.

---

## 8. Tệp sản phẩm và lệnh tái lập

- **Bảng CSV chuẩn hóa (`reports/tuan6/bao/`):**
  - [table1_3methods_overall_4datasets.csv](table1_3methods_overall_4datasets.csv)
  - [table2_3methods_per_class.csv](table2_3methods_per_class.csv)
  - [table3_paired_statistics_and_deltas.csv](table3_paired_statistics_and_deltas.csv)
  - [table4_screening_fp_and_early_exit.csv](table4_screening_fp_and_early_exit.csv)
  - [table5_efficiency_params_hardware_fp16.csv](table5_efficiency_params_hardware_fp16.csv)
  - [week6_3methods_summary.json](week6_3methods_summary.json)
- **Biểu đồ (`image/tuan6/bao/`):**
  - [fig1_3methods_overall_dice_iou_hd95.png](../../../image/tuan6/bao/fig1_3methods_overall_dice_iou_hd95.png)
  - [fig2_per_class_and_localization_gap.png](../../../image/tuan6/bao/fig2_per_class_and_localization_gap.png)
  - [fig3_screening_fp_and_hardware_efficiency.png](../../../image/tuan6/bao/fig3_screening_fp_and_hardware_efficiency.png)
- **Lệnh tái lập và kiểm thử:**
  ```bash
  python -m eval.build_week6_3methods_bao
  python -m unittest tests.test_week6_bao_comparison tests.test_week6_coordination -v
  ```
