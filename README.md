# BrainTumorDetect — ViTSAM + LoRA Multi-Dataset Brain MRI Detection & Segmentation

<p align="center">
  <strong><a href="#english">English</a></strong> &nbsp;|&nbsp;
  <strong><a href="#tiếng-việt">Tiếng Việt</a></strong>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ViT%20%2B%20MedSAM%20%2B%20LoRA-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Next.js" src="https://img.shields.io/badge/Next.js%2015-FastAPI%20MRI%20Studio-000000?logo=nextdotjs&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/Unit%20Tests-185%2F185%20PASS-22C55E">
  <img alt="Architecture" src="https://img.shields.io/badge/deslop--please-0%20errors-10B981">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-blue">
</p>

---

<a id="english"></a>

## English

### 1. Overview & Clinical Decision-Support Disclaimer

**BrainTumorDetect** is an end-to-end **Two-Stage Cascaded Pipeline** combining **Vision Transformer + LoRA (`ViT-LoRA`)** with **Medical Segment Anything Model + LoRA (`MedSAM-LoRA`)** for automated 2D brain tumor screening, classification, localization, and Whole-Tumor (`WT`) segmentation across four public MRI benchmarks, packaged with a 100% offline **Next.js 15 + FastAPI MRI Studio** web application.

> **Clinical Decision-Support Disclaimer:** `BrainTumorDetect` is developed strictly for **academic research and clinical decision-support screening**. It does **not** replace medical diagnosis by board-certified radiologists. Model output probabilities are not calibrated clinical diagnostic probabilities, and physical tumor areas (`mm²`) are computed exclusively when valid spatial calibration (`pixel_spacing_mm`) is available.

### 2. Two-Stage Cascaded Architecture (`5.15M` / `2.85%` Trainable, `19.73 MB` Adapters)

```mermaid
flowchart LR
  IN["MRI Slice\n(2D / 3D Axial)"] --> S1["1. Asymmetric Preprocessing\nSkullCrop + CLAHE (DS1/DS2)\nCLAHE only (DS3 3-plane)\n3D Z-score + Pseudo-RGB (DS4)"]
  S1 --> S2["2. Stage 1: ViT-LoRA (224x224)\nLoRA r=8 on Q,V (0.34% backbone)\n0.92% trainable (3.07 MB)"]
  S2 --> GATE{"3. Early Exit Gate\nP(Tumor) >= tau_cls\n(0.35 - 0.40)"}
  GATE -->|"No (Healthy)"| EXIT["Empty Mask (0 px)\n44.5 ms GPU | 698 MB VRAM\n~223 ms CPU"]
  GATE -->|"Yes (Suspected Tumor)"| PROMPT["Auto-Prompt (0% Manual Box)\nDS1: Attention Rollout + LayerCAM + EDT\nDS2-DS4: ViTDetBoxHead (GIoU + L1)"]
  PROMPT --> S4["4. Stage 2: MedSAM-LoRA (1024x1024)\nLoRA r=8 on Q,V (6.8%, merge_lora)\n+ Unlocked Mask Decoder (93.2%)\n4.63% trainable (16.66 MB) + LRU Cache"]
  S4 --> S5["5. Morphological Postprocessing\nOpening/Closing + Fill Holes\n+ Crop Coordinate Unmapping"]
```

- **Why Dual-Encoder (`180.63M` total)?** Deliberate speed trade-off: healthy MRI slices exit at Stage 1 (`224×224`, `44.5 ms`, `698 MB` VRAM) without paying the heavy `1024×1024` MedSAM image-encoding cost.
- **Why LoRA (`r = 8, α = 16` on `Q, V`)?** Prevents overfitting on small MRI cohorts (`DS1`), fits consumer `4–8 GB VRAM` GPUs on larger benchmarks (`DS3`, `DS4`), and separates compact per-domain checkpoints (`3.07 MB` Stage 1 + `16.66 MB` Stage 2).

### 3. Multi-Domain MRI Benchmarks (`63,437` / `61,096` Cleaned Slices)

| Dataset | Scope & Modality | Classes | Labels | Leakage Audit & Split Policy |
|---|---|---|---|---|
| **DS1 — Navoneel** | `253` 2D slices *(unstripped)* | 2 (`No Tumor`, `Tumor`) | Class only *(weakly supervised)* | Removed `253` subdir duplicates; 5-Fold CV grouped on `22` pixel-duplicate clusters |
| **DS2 — indk214** | **2A:** `2,192` T1ce (`512×512`)<br>**2B:** `7,023` 2D *(unstripped)* | **2A:** 3 tumor types<br>**2B:** 4 classes (`+ No Tumor`) | **2A:** Class + Mask + Box<br>**2B:** Class only | Binarized dirty masks (`> 127`); fixed `16.48%` (`216/1,311`) original test leak via `300` duplicate clusters |
| **DS3 — BRISC 2025** | `6,000` 2D T1 *(Axial, Coronal, Sagittal)* | 4 (`No Tumor`, `Glioma`, `Meningioma`, `Pituitary`) | Class + Mask + Box | Preserved 3-plane geometry (no SkullCrop); grouped `3,646` clusters via Union-Find |
| **DS4 — BraTS 2020** | `369` 3D cases *(skull-stripped, `1 mm³`, `[FLAIR, T1ce, T2]`)* → `47,969` (`WT ≥ 1 px`) / `45,628` (`WT ≥ 50 px`) | Binary (`Glioma` WT vs. healthy slices) | Class + 3D WT Mask + `1.0×1.0 mm²` calibration | **Strict 0% patient-level leakage:** `259 / 55 / 55` independent patient cases |

### 4. Key Experimental Results

| Benchmark | Stage 1 Screening Recall | Oracle Box `MedSAM-LoRA` Dice (vs. Zero-Shot) | 100% Auto End-to-End Dice (`0%` Manual Box) | Early Exit Healthy Specificity |
|---|---:|---:|---:|---:|
| **DS1 (Navoneel)** | `95.48%` | — *(no full GT masks)* | `59.18%` *(Navoneel-40 ref)* | `80.61%` |
| **DS2 (indk214)** | `99.81%` *(Macro `> 98%`)* | **`92.51%`** *(HD95 `-49.1%`)* | `76.81%` | `98.95%` *(DS2B test)* / `96.81%` *(DS3→DS2)* |
| **DS3 (BRISC 2025)** | `99.58%` *(Macro `> 98%`)* | **`93.94%`** *(HD95 `-41.9%`)* | `83.86%` | **`98.34%`** *(FPR `100% → 1.66%`)* |
| **DS4 (BraTS 2020, 55 cases)** | `94.4%` slice / **`100%` case** | **`89.46%`** *(`+15.32 pp`, `55/55` wins, `p = 1.11×10⁻¹⁰`)* | `84.16%` TP / **`79.80%` All** | `97.07%` |

- **Multi-Sequence Ablation (BraTS, `n = 7,006` slices):** `[FLAIR, T1ce, T2]` vs. single-channel `T1ce` improves Accuracy `+10.33 pp`, Box IoU `+12.18 pp`, and Specificity `+18.36 pp` (`p < 10⁻¹²²`).
- **Cross-Dataset Zero-Shot (`DS2 + DS3 → DS1`, `253` images):** `ROC-AUC = 0.9053`, `AP = 0.9418` (threshold recalibration required before enabling Early Exit on unseen domains).
- **Hardware Profiling (RTX 4060 8 GB VRAM):** `Pure FP16` cuts Peak VRAM by **`48.56%`** (down to `1,595 MB`); `AMP FP16 + Early Exit` scans a `155`-slice 3D BraTS volume in **`32.9 s`** (`1.88×` faster than FP32, mean Dice drift `< 0.0009`).
- **Offline MRI Studio Verification:** `40/40` API contract PASS (`DS2 0.7861`, `DS3 0.8299`, `DS4 0.8403` with `medsam_lora` + `1.0×1.0 mm²`), `16/16` edge-case & bomb-guard tests PASS (`10,000×10,000` rejected in `6.68 ms`), LRU 64-slice cache `15.66×–27.88×` speedup.

### 5. MRI Studio Web Application (`100%` Offline Next.js 15 + FastAPI)

| View | Features |
|---|---|
| **Workspace (`/`)** | `100vh` split view, **Side-by-Side / Overlay / Before-After Curtain Slider**, Zoom/Pan, zero-latency Canvas toggles (`Mask`, `Contour`, `Box`, real `LayerCAM` heatmap, `Opacity`), 6 one-click held-out MRI demos, PNG/JSON export |
| **History & Compare (`/history`)** | Local browser session history (`localStorage`), search, and side-by-side comparison of two cases |
| **Models & Presets (`/models`)** | Live backend status (`/api/models/status`), 4 dataset presets (`brisc2025`, `indk214`, `navoneel`, `brats2020`), automatic `medsam_lora` detection, and research disclaimer |

#### Launch Locally (Windows PowerShell)
```powershell
# Terminal 1 — FastAPI AI Backend (port 8000, auto-detects CUDA or pass --device cpu)
$env:NO_ALBUMENTATIONS_UPDATE='1'
.\venv\Scripts\python.exe -m app.api_server --host 127.0.0.1 --port 8000 --local-files-only --preload

# Terminal 2 — Next.js 15 Frontend (port 3000)
cd web
npm.cmd run dev
```
Open **http://127.0.0.1:3000** (or run `.\web\start_studio.ps1` for one-command launch).

### 6. Quick Verification & CLI Commands

```bash
# 1. Run full unit test suite (185 tests across Weeks 1-8 & architectural boundaries)
python -m unittest discover -s tests -p "test_*.py" -v

# 2. Run strict Week 8 cross-check audit (38/38 independent CSV/JSON recalculations, links, disclaimers)
python -m eval.audit_week8_final_crosscheck --strict

# 3. Verify pretrained SAM / MedSAM checkpoint checksums
python -m utils.checkpoints --verify

# 4. Run Week 7 backend acceptance suite (40 real MRI + 16 edge cases)
python -m eval.run_week7_backend_tests
```

### 7. Repository Structure

```text
BrainTumorDetect/
├── app/                # Auto-Only inference backend (RLock, tumor_area, ui_adapter, FastAPI api_server)
├── web/                # Next.js 15 + React 19 + Tailwind CSS offline MRI Studio UI
├── models/             # ViTBaseline, Sam/MedSam wrappers, ViTLoRA + ViTDetBoxHead, AutoPromptGenerator, MedSamLoRA, CascadedPipeline
├── data/               # SkullCrop + CLAHE, DS1-DS4 builders/EDA, transforms, UnifiedBrainMRIDataset
├── dataset/            # Standardized metadata JSONs for DS1, DS2, DS3, and BraTS2020
├── engine/             # Training, evaluation, profiling, and cross-dataset pipelines (Weeks 2-6)
├── eval/               # Statistical tests, failure analysis, consistency audits, and Week 7-8 verification
├── experiments/        # Classical ML & unsupervised baselines (PCA/t-SNE/K-Means/SVM/RF) & LoRA rank ablations
├── utils/              # Focal/GIoU/L1/Dice losses, Dice/IoU/HD95 metrics, postprocessing, symmetry filter, MD5 verifier
├── notebooks/          # 12 clean, zero-output Google Colab GPU notebooks (Weeks 3-6)
├── reports/            # Structured experimental reports & raw CSV/JSON artifacts (tuan1 - tuan7)
├── image/              # Quantitative figures, qualitative grids & MRI Studio screenshots (tuan1 - tuan7)
├── tests/              # 23 automated unit test modules (185 passing tests)
└── configs/            # Unified hyperparameter configuration (default.yaml)
```

### 8. Research Team (Group Alive Idiots — Class 23CVD1)

| Member | Primary Responsibilities (Weeks 1–8) |
|---|---|
| **Huỳnh Nguyễn Nhân Quyết** *(Team Lead)* | Core architecture (`ViT-LoRA`, `AutoPrompt`, `MedSAM-LoRA`, `Cascaded Pipeline`), unsupervised/ML baselines, Week 6 consistency audit, Week 7 Auto-Only backend (`app/`), repository hygiene & final audit |
| **Thái Văn Huy** | 2D datasets `DS1 (Navoneel)` & `DS2 (indk214)`, SkullCrop + CLAHE, `ViT Baseline`/`ViT-LoRA`/`MedSAM-LoRA` + Box Padding ablation, End-to-End `DS1/DS2 + Navoneel-40`, Cross-Dataset Scenario A (`DS2+DS3 → DS1`), Week 7–8 QA |
| **Lâm Gia Bảo** | 3D→2D multi-sequence `DS4 (BraTS2020 [FLAIR, T1ce, T2])`, Zero-shot `SAM` vs `MedSAM`, BraTS `ViT-LoRA` & `MedSAM-LoRA`, End-to-End & `FP16` hardware profiling, 3-method Wilcoxon comparison, Week 7–8 QA |
| **Nguyễn Thành Hải** | `DS3 (BRISC 2025)`, 50-image `SAM Everything Mode` audit, BRISC `ViT-LoRA` & `MedSAM-LoRA` (`Box` vs `Hybrid`), End-to-End & `No Tumor` False Positive tests, 4-dataset Failure Cases & `Bilateral Symmetry Filtering`, Week 7–8 edge-case QA |
| **Nguyễn Phước Hoàng Quân** | Academic report documentation, system diagrams, visual layouts, and 3-panel web UI & demo presentation |

---

<a id="tiếng-việt"></a>

## Tiếng Việt

### 1. Tổng quan & Tuyên bố Giới hạn Lâm sàng

**BrainTumorDetect** xây dựng **Pipeline nối tiếp hai nhánh (Two-Stage Cascaded Pipeline)** kết hợp **ViT-LoRA** (sàng lọc khối u, phân loại và tự sinh khung hộp) với **MedSAM-LoRA** (phân vùng chi tiết đường biên khối u toàn phần `Whole Tumor — WT`) trên 4 bộ dữ liệu MRI công khai, đóng gói cùng ứng dụng web chạy nội bộ 100% **MRI Studio (`Next.js 15 + FastAPI`)**.

> **Tuyên bố giới hạn hỗ trợ lâm sàng (Clinical Decision-Support Disclaimer):** Hệ thống `BrainTumorDetect` được phát triển phục vụ mục đích **nghiên cứu học thuật và hỗ trợ ra quyết định lâm sàng (*decision-support*)**, **không thay thế** chẩn đoán y khoa của bác sĩ chuyên khoa Chẩn đoán hình ảnh. Xác suất đầu ra của mô hình không đồng nhất với xác suất chẩn đoán lâm sàng; diện tích vật lý (`mm²`) chỉ hiển thị khi có thông số hiệu chuẩn không gian hợp lệ (`pixel_spacing_mm`).

### 2. Kiến trúc Nối tiếp 5 Tầng (`2,85%` Tham số Khả huấn — `19,73 MB` Trọng số Tinh chỉnh)

1. **Tầng 1 — Tiền xử lý bất đối xứng:** `SkullCrop (thresh=45, erode/dilate=2, fallback <20%) + CLAHE` trên `DS1/DS2` (loại trung vị `10,4%–28,1%` viền đen); giữ nguyên tỷ lệ 3 mặt phẳng `Axial/Coronal/Sagittal` + `CLAHE` trên `DS3`; chuẩn hóa Z-score 3D vùng nhu mô não và ghép 3 chuỗi xung `[FLAIR, T1ce, T2]` thành ảnh 3 kênh trên `DS4`.
2. **Tầng 2 — Nhánh 1 (`ViT-LoRA` `224×224`):** Gắn LoRA (`r = 8, α = 16`) trên `Query` và `Value` (`294.912` tham số = `0,34%` backbone; tổng khả huấn Nhánh 1 chỉ `0,92%` / `0,80M`, tệp `3,07 MB`). Tự sinh lời nhắc `0%` vẽ hộp thủ công qua 2 cơ chế: giám sát yếu (`Attention Rollout + LayerCAM + EDT`) cho `DS1` và đầu hồi quy `ViTDetBoxHead` (`GIoU + L1`) cho `DS2–DS4`.
3. **Tầng 3 — Cổng ngắt sớm (`Early Exit`, $\tau_{\text{cls}} \in [0{,}35;\, 0{,}40]$):** Nếu $P(\text{Tumor}) = 1 - P(\text{No\_Tumor}) < \tau_{\text{cls}}$, hệ thống lập tức trả mặt nạ rỗng `0 px` trong **`44,5 ms` (`698 MB` VRAM)** trên GPU (hoặc `~223 ms` trên CPU), bỏ qua hoàn toàn Nhánh 2 để chặn báo động giả.
4. **Tầng 4 — Nhánh 2 (`MedSAM-LoRA` `1024×1024`):** Đóng băng bộ mã hóa ảnh `89,67M` kèm `LoRAQKV` (`294.912` tham số = `6,8%` khả huấn, bật `merge_lora`) và mở khóa toàn phần `Mask Decoder` (`4,06M` = `93,2%`), tổng khả huấn `4,63%` (`16,66 MB`), huấn luyện bằng `0,5 Dice + 0,5 Binary Focal` + rung hộp `±10 px`, tích hợp bộ đệm LRU `64` lát.
5. **Tầng 5 — Hậu xử lý hình thái học:** Phép mở/đóng, lấp lỗ rỗng, lọc thành phần liên thông và chiếu ngược tọa độ về ảnh gốc.

### 3. Bốn Bộ Dữ liệu MRI & Kiểm toán Chống Rò rỉ

| Bộ dữ liệu | Quy mô & Chuỗi xung | Lớp bệnh lý | Nhãn sẵn có | Kiểm toán rò rỉ & Phân hoạch |
|---|---|---|---|---|
| **DS1 (`Navoneel`)** | `253` ảnh 2D *(chưa bóc sọ)* | 2 lớp (`Không u`, `Có u`) | Chỉ nhãn lớp | Xóa `253` tệp lặp thư mục con; 5-Fold CV theo `22` cụm trùng pixel |
| **DS2 (`indk214`)** | **2A:** `2.192` T1ce (`512×512`)<br>**2B:** `7.023` ảnh 2D | **2A:** 3 loại u<br>**2B:** 4 lớp (`+ Không u`) | **2A:** Nhãn + Mask + Box<br>**2B:** Chỉ nhãn | Nhị phân hóa mặt nạ lệch nền (`> 127`); khắc phục `16,48%` (`216/1.311`) rò rỉ tập test gốc qua `300` cụm trùng |
| **DS3 (`BRISC 2025`)** | `6.000` ảnh 2D T1 *(đủ 3 mặt phẳng Ax/Cor/Sag)* | 4 lớp (`Không u`, `Glioma`, `Meningioma`, `Pituitary`) | Nhãn + Mask + Box | Không cắt sọ để bảo toàn tỷ lệ 3 mặt phẳng; gom `3.646` cụm bằng Union-Find |
| **DS4 (`BraTS 2020`)** | `369` ca 3D *(bóc sọ sẵn, `1 mm³`, `[FLAIR, T1ce, T2]`)* → `47.969` (`≥1 px`) / `45.628` (`≥50 px`) | 2 lớp (`Glioma` WT / lát lành) | Nhãn + Mask 3D WT + hiệu chuẩn `1,0×1,0 mm²` | **Đảm bảo 0% rò rỉ cấp ca bệnh:** chia chặt `259 / 55 / 55` bệnh nhân độc lập |

### 4. Kết quả Thực nghiệm & Báo cáo Nổi bật theo Tuần (`reports/` & `image/`)

- **Tuần 1 — Tiền xử lý, EDA & Học không giám sát:** [fig1_multi_dataset_preprocessing_flowchart.png](image/tuan1/fig1_multi_dataset_preprocessing_flowchart.png), [fig2_four_datasets_class_distribution.png](image/tuan1/fig2_four_datasets_class_distribution.png), [fig4_unsupervised_pca_tsne_kmeans.png](image/tuan1/fig4_unsupervised_pca_tsne_kmeans.png).
- **Tuần 2 — ML Cổ điển, ViT Baseline & Zero-shot SAM/MedSAM:** [BAO_CAO_PCA_TSNE_KMEANS_SVM_RF.md](reports/tuan2/unsupervised_ml_baselines/BAO_CAO_PCA_TSNE_KMEANS_SVM_RF.md), [sam_everything_summary_figure.png](image/tuan2/sam_everything_summary_figure.png) (`89,77%` mask tràn viền sọ khi thiếu lời nhắc), [zeroshot_sam_vs_medsam_dice_boxplot.png](image/tuan2/zeroshot_sam_vs_medsam_dice_boxplot.png).
- **Tuần 3 — `ViT-LoRA` & Tự sinh Lời nhắc:** [fig1_lora_params_and_training_curves.png](image/tuan3/fig1_lora_params_and_training_curves.png), [fig2_mechanism1_rollout_layercam_ds1.png](image/tuan3/fig2_mechanism1_rollout_layercam_ds1.png), [fig3_mechanism2_vitdet_box_head_ds2_ds3_ds4.png](image/tuan3/fig3_mechanism2_vitdet_box_head_ds2_ds3_ds4.png).
- **Tuần 4 — Tinh chỉnh `MedSAM-LoRA` (Oracle Box):**
  - `DS2 (indk214)` — **`92,51%` Dice** (`HD95 -49,1%`): [BAO_CAO_TUAN4.md](reports/tuan4/medsam_lora_huy/BAO_CAO_TUAN4.md).
  - `DS3 (BRISC 2025)` — **`93,94%` Dice** (`HD95 -41,9%`): [BAO_CAO_TUAN4.md](reports/tuan4/medsam_lora_hai/BAO_CAO_TUAN4.md), [fig2_per_class_tumor_comparison.png](image/tuan4/hai/fig2_per_class_tumor_comparison.png).
  - `DS4 (BraTS 2020)` — **`89,46%` Case Dice** (`+15,32` đpt, thắng `55/55` ca, `HD95 = 21,28 px`): [BAO_CAO_TUAN4.md](reports/tuan4/medsam_lora_bao/BAO_CAO_TUAN4.md), [week4_dice_hd95_comparison.png](image/tuan4/bao/week4_dice_hd95_comparison.png).
- **Tuần 5 — End-to-End 100% Tự động, Early Exit & FP16 Profiling:**
  - Pipeline hợp nhất: [BAO_CAO_TUAN5.md](reports/tuan5/BAO_CAO_TUAN5.md).
  - `DS1/DS2` (`Tumor Recall` `95,48%` / `99,81%`, `E2E Dice` `76,81%` trên DS2): [README.md](reports/tuan5/huy_ds12/README.md).
  - `DS3` (`Tumor Recall` `99,58%`, `E2E Dice` `83,86%`, `Specificity` ảnh lành `98,34%` trên BRISC và `96,81%` trên DS2): [BAO_CAO_TUAN5_HAI.md](reports/tuan5/hai/BAO_CAO_TUAN5_HAI.md), [fig3_fp_notumor_threshold_sweep.png](image/tuan5/hai/fig3_fp_notumor_threshold_sweep.png).
  - `DS4` (`Recall` `94,4%` lát / `100%` ca, `E2E Dice` `84,16%` TP / `79,80%` All; `Pure FP16` giảm `48,56%` VRAM còn `1.595 MB`, quét 155 lát trong `32,9 s`): [BAO_CAO_TUAN5_BAO.md](reports/tuan5/bao/BAO_CAO_TUAN5_BAO.md), [fig2_fp16_hardware_profiling.png](image/tuan5/bao/fig2_fp16_hardware_profiling.png).
- **Tuần 6 — Kiểm toán Nhất quán, Đối sánh 3 Phương pháp, Ca lỗi & Kiểm thử Chéo:**
  - Kiểm toán tổng thể: [BAO_CAO_TUAN6_QUYET.md](reports/tuan6/BAO_CAO_TUAN6_QUYET.md), [fig1_master_progression_week2_to_week5.png](image/tuan6/fig1_master_progression_week2_to_week5.png).
  - Đối sánh 3 phương pháp & Wilcoxon (`9/9` cặp `p < 10⁻⁷`): [BAO_CAO_TUAN6_BAO.md](reports/tuan6/bao/BAO_CAO_TUAN6_BAO.md).
  - Phân tích ca lỗi (`8.689` mẫu) & `Bilateral Symmetry Filtering`: [BAO_CAO_TUAN6_HAI.md](reports/tuan6/hai/BAO_CAO_TUAN6_HAI.md).
  - Kiểm thử chéo Kịch bản A (`DS2+DS3 → DS1`, `ROC-AUC = 0,9053`, `AP = 0,9418`): [README.md](reports/tuan6/huy_scenario_a/README.md).
- **Tuần 7 & 8 — Backend Tự động, Web MRI Studio & Kiểm tra Chéo:**
  - Kiểm thử chấp nhận Backend (`40/40` API PASS, `16/16` ngoại lệ PASS, `DS4` `10/10` mẫu đạt Mean Dice `0,8403` với `medsam_lora` + hiệu chuẩn `1,0×1,0 mm²`, Cache Hit tăng tốc `15,66×–27,88×`): [BAO_CAO_TUAN7_BACKEND.md](reports/tuan7/BAO_CAO_TUAN7_BACKEND.md).
  - Kiểm tra chéo 100% số liệu tự động: [audit_week8_final_crosscheck.py](eval/audit_week8_final_crosscheck.py) (`PASS 38/38`).

### 5. Quy ước Chỉ số Đánh giá

| Nhóm | Chỉ số chuẩn | Ý nghĩa |
|---|---|---|
| **Sàng lọc (Nhánh 1)** | `Tumor Recall` (`Sensitivity`) | Tỷ lệ bắt đúng lát/ca có u với $P(\text{Tumor}) = 1 - P(\text{No\_Tumor}) \ge \tau_{\text{cls}}$. |
| **Phân loại 4 lớp** | `Macro Recall`, `Macro F1`, `Macro ROC-AUC` | Trung bình đều trên 4 lớp (`No Tumor`, `Glioma`, `Meningioma`, `Pituitary`). |
| **Định vị hộp** | `Box IoU`, `Box IoU@0.50`, `Pointing Game` | Chất lượng khung hộp dự đoán của `ViTDetBoxHead` / Heatmap so với hộp chuẩn. |
| **Phân vùng (Nhánh 2)** | `Mask Dice`, `Mask IoU`, `HD95 (px/mm)` | Độ chồng lấp diện tích và sai số đường viền phân vị 95%; luôn tách bạch **`Oracle Box`** với **`End-to-End`**. |

### 6. Hướng dẫn Chạy Nhanh (MRI Studio & Kiểm thử)

```powershell
# 1. Chạy bộ kiểm thử tự động (185/185 tests PASS)
$env:NO_ALBUMENTATIONS_UPDATE='1'
.\venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

# 2. Kiểm tra chéo 100% số liệu, liên kết và vệ sinh tài liệu
.\venv\Scripts\python.exe -m eval.audit_week8_final_crosscheck --strict

# 3. Khởi chạy Web MRI Studio (100% ngoại tuyến — FastAPI :8000 + Next.js :3000)
# Cửa sổ 1 (Backend AI):
.\venv\Scripts\python.exe -m app.api_server --host 127.0.0.1 --port 8000 --local-files-only --preload
# Cửa sổ 2 (Frontend Web):
cd web; npm.cmd run dev
```

Truy cập giao diện tại **http://127.0.0.1:3000** (hoặc chạy 1 lệnh `.\web\start_studio.ps1`).
