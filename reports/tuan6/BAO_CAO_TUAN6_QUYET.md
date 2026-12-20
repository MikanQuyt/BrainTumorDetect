# BÁO CÁO TUẦN 6 — Điều phối Kiểm thử Chéo & Kiểm toán Tính Nhất quán Toàn bộ Số liệu Thực nghiệm

**Thành viên phụ trách:** Huỳnh Nguyễn Nhân Quyết  
**Nhánh làm việc:** `HNNQuyet_tuan6` (phân nhánh từ `dev`)  
**Nội dung thực hiện:**
- Điều phối kiểm thử chéo **Kịch bản A** (*Train `DS2 + DS3` → Zero-shot Test `DS1 Navoneel 253 ảnh`*), kiểm toán tính nhất quán toàn bộ số liệu thực nghiệm trên 4 bộ dữ liệu MRI và trích xuất danh mục ca lỗi.

---

## 1. Kết quả Kiểm toán Toàn vẹn Dữ liệu & Chống Rò rỉ Liên miền (`eval/audit_week6_consistency.py`)

### 1.1. Kiểm toán Chia tập Nội bộ 4 Bộ dữ liệu (`Train / Val / Test`)
| Bộ Dữ liệu | Tổng bản ghi | Phân chia `Train / Val / Test` | Trùng đường dẫn giữa các tập | Rò rỉ nhóm (`patient_id` / `volume`) | Kết luận |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`DS1: Navoneel`** | `253` | `158 / 43 / 52` (`5-Fold CV`) | `0` | — | **PASS** *(lưu ý: `Y92.jpg` & `Y92.png` trùng tên xuất `Y92.png` trong `ds1_cropped`, Huy chạy từ ảnh gốc 253 tệp)* |
| **`DS2: indk214`** | `9.215` | `6.464 / 1.393 / 1.358` *(repo)* / `6.461 / 1.393 / 1.361` *(W3–W5 Huy)* | `0` | — | **PASS** *(khác biệt chia tập cục bộ đã ghi nhận)* |
| **`DS3: BRISC 2025`** | `6.000` | `4.200 / 900 / 900` | `0` | `0` (`patient_id`) | **PASS** *(khớp 900/900 với W5 Test)* |
| **`DS4: BraTS2020`** | `45.628` *(repo)* / `42.034` *(W3–W5 Bảo)* | `32.058 / 6.796 / 6.774` *(repo)* / `29.772 / 6.087 / 6.175` *(Bảo)* | `0` | `0` (`volume`) | **PASS** *(khác biệt chia tập cục bộ đã ghi nhận)* |

### 1.2. Kiểm toán Trùng lặp Ảnh Liên miền cho Kịch bản Chéo A (`DS2 + DS3` vs. `DS1`)
Quét trực tiếp toàn bộ **`15.468` bản ghi ảnh MRI** (`253` bản ghi DS1 + `9.215` ảnh DS2 + `6.000` ảnh DS3) bằng mã băm pixel giải mã (`SHA-256`) và cảm nhận hình ảnh (`64-bit dHash`, `dhash_max_hamming = 0`):
- **Trạng thái kiểm toán (`scenario_a_dedup_audit.json`):** **`WARN_OVERLAP_DETECTED`** (phát hiện 1 cặp cận trùng, tự động đưa vào danh sách loại trừ trước huấn luyện).
- **Trùng khớp pixel tuyệt đối (`Exact SHA-256 Overlap`):** **`0 / 15.215`** (`0,00%`).
- **Trùng cận thị giác chặt (`dHash Hamming = 0`):** phát hiện **`1`** cặp ảnh gần giống nhau giữa `DS2` và `DS1`:
  - `dataset/ds2_cropped/images/training_notumor_enh_Tr-no_1005.png` ↔ `dataset/ds1_cropped/no/no 9.png`.
- **Đối chiếu với bộ lọc bảo thủ đa tiêu chí của Thái Văn Huy (`data/prepare_scenario_a_huy.py`):** Khi mở rộng so sánh `pHash` (Hamming ≤ `10`) + tương quan cường độ (`≥ 0,965`) trên cả ảnh gốc, ảnh crop và bản lật ngang, Huy loại trừ thêm **`421` ảnh nguồn nghi trùng `Navoneel`** và **`2.928` ảnh train nghi trùng validation nguồn** (còn `7.378` ảnh train và `2.227` ảnh validation nguồn sạch rò rỉ). Hai mức lọc (`dHash = 0` vs `pHash ≤ 10 + corr ≥ 0,965`) phản ánh hai ngưỡng chặt/bảo thủ bổ trợ nhau.
- **Biện pháp điều phối tự động:** Lưu danh sách loại trừ tại [scenario_a_dedup_audit.json](scenario_a_dedup_audit.json) để [eval_cross_dataset_scenario_a.py](../../engine/eval_cross_dataset_scenario_a.py) và [prepare_scenario_a_huy.py](../../data/prepare_scenario_a_huy.py) tự động loại mẫu trùng trước khi huấn luyện Kịch bản chéo A.

---

## 2. Kiểm toán Tính Nhất quán Số liệu Thực nghiệm Tuần 2 → Tuần 5

### 2.1. Xác minh Tái tính toán Độc lập từ Raw CSV (`per_sample` / `per_case`)
- Toàn bộ **`20 / 20` phép kiểm định tái tính toán** (trên `ds1_predictions.csv`, `ds1_gold40_predictions.csv`, `ds2_predictions.csv`, `per_sample_predictions.csv` Tuần 4 Hải, `e2e_brisc2025_per_sample.csv`, `per_case_comparison.csv` Tuần 4 Bảo, `e2e_brats2020_per_case.csv` và `e2e_brats2020_per_sample.csv`) đều đạt **`PASS (sai lệch tuyệt đối < 10⁻³)`** — xem chi tiết tại [master_consistency_audit.json](master_consistency_audit.json).

### 2.2. Các điểm khác biệt nhỏ cần thống nhất cách diễn giải khi viết Chương 4
1. **`DS2` Tuần 4 Auto-Box (`77,25%` Dice) vs. Tuần 5 Full Cascade (`76,81%` Dice):** Chênh `-0,44%` là hợp lệ do Tuần 4 đánh giá trên ảnh đã cắt sọ lưu sẵn, còn Tuần 5 chạy toàn luồng từ ảnh gốc → cắt sọ → ánh xạ ngược mặt nạ về hệ tọa độ gốc và hậu xử lý hình thái học.
2. **`DS3 BRISC 2025` Tuần 3 (`98,11%` Accuracy) vs. Tuần 5 (`98,00%` Accuracy):** Chênh đúng `1 / 900` ảnh giữa lớp `Glioma` và `Meningioma` do suy luận `FP16` ở Tuần 5 so với `FP32` ở Tuần 3; chỉ số **sàng lọc nhị phân `Tumor Recall = 99,58%` (`716/719`) và `Specificity = 98,34%` (`178/181`) khớp tuyệt đối 100%**.
3. **`DS4 BraTS2020` (`Tumor Recall = 94,40%` ở mức lát cắt `n = 6.175`):** `189` lát `FN` chủ yếu rơi vào các lát cắt cực biên đỉnh/đáy khối u có diện tích siêu nhỏ (`< 1,5%` diện tích lát cắt); ở **mức bệnh nhân (`Case-level`)**, hệ thống phát hiện đúng **`55 / 55` ca (`100%`)** và đạt `Case Mask Dice = 84,16%` (TP) / `79,80%` (All Tumor).

### 2.3. Bảng Nguồn Sự thật (Master Source-of-Truth) — Đối sánh 3 Phương pháp
Trích từ [master_3methods_baseline_table.csv](master_3methods_baseline_table.csv) và trực quan hóa tại [fig1_master_progression_week2_to_week5.png](../../image/tuan6/fig1_master_progression_week2_to_week5.png):

| Bộ Dữ liệu | Phương pháp | Tập đánh giá (`n`) | Mask Dice (%) | Mask IoU (%) | HD95 ↓ (`px`) | Cơ chế Prompt |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`DS2: indk214`** | 1. `SAM gốc` (Zero-shot) | `2.192` | `84,79%` | `75,08%` | `—` | Oracle Box (Thủ công) |
| **`DS2: indk214`** | 2. `MedSAM` (Zero-shot) | `2.192` / `329` test | `84,51%` | `74,34%` | `11,81` | Oracle (`329 test = 84,21%`; `Auto-Box = 72,41%, HD95 = 24,03 px`) |
| **`DS2: indk214`** | 3a. **`ViTSAM + LoRA` (Oracle)** | `329` test | **`92,51%`** | **`86,34%`** | **`6,02`** | Oracle Upper-bound (Tuần 4) |
| **`DS2: indk214`** | 3b. **`ViTSAM + LoRA` (End-to-End)** | `329` test | **`76,81%`** | **`66,62%`** | **`21,58`** | **Tự động 100%** (Tuần 5) |
| **`DS3: BRISC 2025`** | 1. `SAM gốc` (`Everything Mode`) | `50` ảnh (`18` GT) | `43,61%` | `—` | `—` | Không Prompt (`89,77%` bắt nhầm sọ) |
| **`DS3: BRISC 2025`** | 2. `MedSAM` (Zero-shot) | `719` test | `88,54%` | `80,60%` | `21,51` | Oracle Box (Thủ công) |
| **`DS3: BRISC 2025`** | 3a. **`ViTSAM + LoRA` (Oracle)** | `719` test | **`93,94%`** | **`88,92%`** | **`12,50`** | Oracle Upper-bound (Tuần 4) |
| **`DS3: BRISC 2025`** | 3b. **`ViTSAM + LoRA` (End-to-End)** | `719` test | **`83,86%`** | **`76,80%`** | **`17,40`** | **Tự động 100% (`Box`)** (Tuần 5) |
| **`DS4: BraTS2020`** | 1. `SAM gốc` (Zero-shot, Case) | `55` ca val | `77,74%` | `67,05%` | `—` | Oracle Box (Thủ công) |
| **`DS4: BraTS2020`** | 2. `MedSAM` (Zero-shot, Case) | `55` ca test | `76,64%` | `65,30%` | `39,99` | Oracle Box (Thủ công) |
| **`DS4: BraTS2020`** | 3a. **`ViTSAM + LoRA` (Oracle, Case)** | `55` ca test | **`89,46%`** | **`82,09%`** | **`21,28`** | Oracle Upper-bound (Tuần 4) |
| **`DS4: BraTS2020`** | 3b. **`ViTSAM + LoRA` (End-to-End, Case)** | `55` ca test | **`84,16%`** | **`75,46%`** | **`44,12`** | **Tự động 100%** (`All-Tumor = 79,80%`) |

![Tổng quan kiểm toán Tuần 2 đến Tuần 5](../../image/tuan6/fig1_master_progression_week2_to_week5.png)

---

## 3. Điều phối Kiểm thử Chéo Kịch bản A & Trích xuất Ca Lỗi 4 Bộ Dữ liệu

### 3.1. Công cụ & Kết quả Thực nghiệm Kiểm thử Chéo Kịch bản A (`DS2 + DS3 → DS1 Navoneel`)
- **Script chuẩn hóa:** [eval_cross_dataset_scenario_a.py](../../engine/eval_cross_dataset_scenario_a.py), [prepare_scenario_a_huy.py](../../data/prepare_scenario_a_huy.py), [train_scenario_a_huy.py](../../engine/train_scenario_a_huy.py) và notebook [Week6_CrossDataset_ScenarioA_Colab.ipynb](../../notebooks/Week6_CrossDataset_ScenarioA_Colab.ipynb).
- **Kết quả Zero-shot thực tế trên toàn bộ `253` ảnh `DS1 Navoneel`** (báo cáo chi tiết tại [huy_scenario_a/README.md](huy_scenario_a/README.md) và [summary.json](huy_scenario_a/results/summary.json)):
  - **Khả năng xếp hạng độc lập ngưỡng:** **`ROC-AUC = 0,9053`**, **`Average Precision (AP) = 0,9418`** (`PR-AUC hình thang = 0,9416`), xác nhận đặc trưng học từ `DS2 + DS3` vẫn phân tách tốt khối u trên miền `Navoneel` lạ.
  - **Hiệu ứng dịch chuyển hiệu chỉnh xác suất liên miền (`Domain Calibration Shift`):**
    | Ngưỡng áp dụng ($\tau$) | `TP / FN / TN / FP` | Accuracy (%) | Tumor Recall (%) | Specificity (%) | Precision (%) | Tumor F1 (%) |
    | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
    | **`τ = 0,85`** *(chọn trên Val nguồn)* | `73 / 82 / 96 / 2` | `66,80%` | `47,10%` | `97,96%` | `97,33%` | `63,48%` |
    | **`τ = 0,50`** *(cố định đối chiếu)* | `85 / 70 / 95 / 3` | `71,15%` | `54,84%` | `96,94%` | `96,59%` | `69,96%` |
    | **`τ = 0,35` & `0,40`** *(ngưỡng dự án)* | `90 / 65 / 95 / 3` | `73,12%` | `58,06%` | `96,94%` | `96,77%` | `72,58%` |
  - **Kết luận điều phối:** Dù `ROC-AUC = 0,9053`, việc chuyển thẳng ngưỡng xác suất từ miền nguồn sang miền đích làm `Recall` tụt mạnh xuống `47,10%–58,06%` (dưới mục tiêu sàng lọc `95%`), chứng minh sự cần thiết của hiệu chỉnh ngưỡng/nhiệt độ (*temperature scaling / target calibration*) khi triển khai liên bệnh viện.

### 3.2. Phân tích Định lượng & Trích xuất Ca Lỗi trên 4 Bộ Dữ liệu
Chạy [extract_failure_cases.py](../../eval/extract_failure_cases.py) trực tiếp trên toàn bộ log `per_sample` Tuần 5 thu được [failure_cases_summary.json](failure_cases_summary.json), [failure_cases_top_index.csv](failure_cases_top_index.csv) (`48` ca lỗi nặng nhất chia đều 4 bộ dữ liệu) và biểu đồ [fig2_cross_dataset_failure_overview.png](../../image/tuan6/fig2_cross_dataset_failure_overview.png):

| Bộ Dữ liệu | Tổng mẫu kiểm thử | Mẫu phân vùng | Bỏ sót u (`FN`) | Báo giả (`FP`) | Phân vùng khó `Mask Dice < 65%` *(TP-only / All-Tumor Hải)* | Điểm nổi bật từ phân tích tự động |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`DS1: Navoneel`** | `253` | `40` | `7` (`2,8%`) | `19` (`7,5%`) | `13` TP / `16` All *(+3 FN)* | Lệch hộp giám sát yếu (Rollout+LayerCAM) khi không có nhãn Box |
| **`DS2: indk214`** | `1.361` | `329` | `2` (`0,1%`) | `3` (`0,2%`) | `62` TP / `62` All *(0 FN seg)* | **`42/62` (`67,7%`) trên ảnh `512×512` (`27` trên `crop_box` của Hải) là u siêu nhỏ `< 1,5%`**; `r(Box IoU, Mask Dice) = 0,94` |
| **`DS3: BRISC 2025`** | `900` | `719` | `3` (`0,3%`) | `3` (`0,3%`) | `89` TP / `92` All *(+3 FN; `64` HD95>50 / `87` HD95>40)* | Tập trung ở `Glioma` biên mờ thâm nhiễm; `r(Box IoU, Mask Dice) = 0,86` |
| **`DS4: BraTS2020`** | `6.175` | `3.373` | `189` (`3,1%`) | `82` (`1,3%`) | `297` TP / `486` All *(+189 FN)* | `413` lát FN/Dice thấp (`617` trên toàn tập lỗi Hải) liên quan lát cắt siêu nhỏ đỉnh/đáy khối u; `r = 0,76` |

- **Đối chiếu nhất quán với báo cáo Nguyễn Thanh Hải ([hai/BAO_CAO_TUAN6_HAI.md](hai/BAO_CAO_TUAN6_HAI.md)):** Mọi chênh lệch số đếm đều xuất phát từ quy ước định nghĩa đã minh bạch hóa: `extract_failure_cases.py` đếm `low_dice_lt65` tách riêng `FN` (TP-only), dùng mẫu số ảnh gốc `H×W` cho `DS2` và ngưỡng `HD95 > 50 px`; trong khi `analyze_week6_failure_hai.py` gộp `FN` vào tổng All-Tumor `Dice < 65%`, dùng diện tích `crop_box` cho `DS2` và ngưỡng `HD95 > 40 px`.

- **Hướng phát triển đề xuất:** Áp dụng **Bilateral Symmetry Filtering** (so sánh đối xứng hai bán cầu não trái – phải để loại điểm nóng đối xứng giả tại não thất bên/mạch máu sọ) giúp giảm các ca `FP` và sai lệch hộp ở vùng sát não thất.

![Phân tích ca lỗi 4 bộ dữ liệu](../../image/tuan6/fig2_cross_dataset_failure_overview.png)

---

## 4. Lệnh Tái lập & Kiểm thử Tự động (Tuần 6)
```bash
# 1. Chạy bộ kiểm thử đơn vị Tuần 6 (kiểm toán, chống rò rỉ Kịch bản A & trích xuất ca lỗi)
python -m unittest tests.test_week6_coordination -v

# 2. Chạy kiểm toán tính nhất quán toàn bộ số liệu Tuần 1-5 & quét trùng lặp liên miền DS1-DS3
python -m eval.audit_week6_consistency

# 3. Trích xuất danh sách ca lỗi trên cả 4 bộ dữ liệu từ log Tuần 5
python -m eval.extract_failure_cases

# 4. Chạy Kiểm thử Chéo Kịch bản A (Train DS2+DS3 -> Zero-shot Test DS1 253 ảnh) trên GPU Colab
python -m engine.eval_cross_dataset_scenario_a \
    --train-combined --dedup-audit reports/tuan6/scenario_a_dedup_audit.json \
    --epochs 15 --batch-size 32 --primary-tau 0.35 --amp \
    --out-dir /content/drive/MyDrive/BrainTumorDetect/week6_scenario_a
```
