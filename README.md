# BrainTumorDetect — Hệ thống Phát hiện & Phân vùng Khối u Não trên Ảnh MRI kết hợp ViT-LoRA và MedSAM

Dự án xây dựng kiến trúc hai nhánh nối tiếp (**Two-Stage Cascaded Pipeline**) cho bài toán **hỗ trợ sàng lọc và phân vùng khối u não** đa bộ dữ liệu MRI:

> **Tuyên bố giới hạn hỗ trợ lâm sàng (Clinical Decision-Support Disclaimer):** Hệ thống `BrainTumorDetect` được phát triển nhằm mục đích **nghiên cứu học thuật và hỗ trợ ra quyết định lâm sàng (*decision-support*)**, **không thay thế** chẩn đoán y khoa của bác sĩ chuyên khoa Chẩn đoán hình ảnh. Mọi kết quả phân loại, mặt nạ phân vùng và diện tích khối u cần được bác sĩ kiểm chứng trước khi sử dụng lâm sàng.

### Phân công Nhiệm vụ Nhóm Nghiên cứu (Đội hình 5 Thành viên — Kịch bản 1)
| Thành viên | Vai trò & Phạm vi phụ trách chính (Tuần 1–8) |
| :--- | :--- |
| **Huỳnh Nguyễn Nhân Quyết** *(Trưởng nhóm)* | Kiến trúc lõi (`ViT-LoRA`, `AutoPrompt`, `MedSAM-LoRA`, `Cascaded Pipeline`), học không giám sát & ML cổ điển, điều phối kiểm toán Tuần 6, Backend suy luận Tự động & mô-đun diện tích Tuần 7 (`app/`), rà soát kho mã nguồn & Mock Defense Tuần 8 |
| **Thái Văn Huy** | Dữ liệu 2D `DS1 (Navoneel)` & `DS2 (indk214)`, tiền xử lý cắt sọ + CLAHE, `ViT Baseline`, `ViT-LoRA`, `MedSAM-LoRA` + khảo sát `Box Padding`, End-to-End `DS1/DS2 + Navoneel-40`, Kiểm thử chéo Kịch bản A (`DS2+DS3 → DS1`), kiểm thử Backend & Q&A Tuần 7–8 |
| **Lâm Gia Bảo** | Dữ liệu đa xung 3D→2D `DS4 (BraTS2020 [FLAIR, T1ce, T2])`, Zero-shot `SAM` vs `MedSAM` Tuần 2, `ViT-LoRA` & `MedSAM-LoRA` trên BraTS2020, End-to-End & `FP16 Hardware Profiling` Tuần 5, Đối sánh 3 phương pháp & Wilcoxon Tuần 6, kiểm thử Backend & Q&A Tuần 7–8 |
| **Nguyễn Thành Hải** | Dữ liệu `DS3 (BRISC 2025)`, kiểm thử `SAM Everything Mode` 50 ảnh, `ViT-LoRA` & `MedSAM-LoRA` + Ablation `Box` vs `Hybrid`, End-to-End & `False Positive Test (no_tumor)`, Phân tích Failure Cases 4 bộ dữ liệu + prototype `Bilateral Symmetry Filtering`, kiểm thử Backend + ngoại lệ & Q&A Tuần 7–8 |
| **Nguyễn Phước Hoàng Quân** | Báo cáo học thuật tổng kết (Chương 1–4), sơ đồ kiến trúc, trực quan hóa báo cáo, giao diện Web 3 khung `Gradio/Streamlit` Tuần 7, bộ Slide thuyết trình & Video thuyết trình Tuần 8 |

---
1. **Nhánh 1 (`ViT-LoRA` + `Auto-Prompt Generator`):** Tinh chỉnh hiệu quả tham số (**PEFT LoRA**, `< 1%` tham số khả huấn) trên 12 tầng Self-Attention của `google/vit-base-patch16-224-in21k` để đạt độ nhạy sàng lọc khối u cao (**`Tumor Recall / Sensitivity > 95%`** trên toàn bộ tập dữ liệu và **`Macro Recall 4 lớp > 98%`** trên DS2/DS3), đồng thời tự động sinh lời nhắc lai (**Hybrid Prompt**: Hộp giới hạn + Điểm cực đại Dương/Âm) qua 2 cơ chế:
   - **Cơ chế (1) — Giám sát yếu (`Attention Rollout + LayerCAM` + Lọc viền hộp sọ):** Dành cho Dataset 1 (`Navoneel`) không có nhãn Bounding Box/Mask.
   - **Cơ chế (2) — Giám sát có nhãn hộp (`ViTDetBoxHead` SFP + `GIoU + L1 Loss`):** Dành cho Dataset 2 (`indk214`), Dataset 3 (`BRISC 2025`) và Dataset 4 (`BraTS2020`).
2. **Nhánh 2 (`MedSAM` / `MedSAM-LoRA`):** Nhận lời nhắc tự sinh từ Nhánh 1 để phân vùng chính xác ranh giới khối u trên hệ tọa độ `1024×1024`.

---

## 1. Cấu trúc Thư mục Dự án (Nhánh `dev`)

```text
BrainTumorDetect/
├── app/                            # [Tuần 7] Backend suy luận Tự động & FastAPI REST API cho MRI Studio
│   ├── __init__.py                 # Public API exports thuần Python (không import Gradio/Streamlit)
│   ├── inference_service.py        # AutoInferenceService, render_overlay_rgb, thread-safe RLock, validation & error codes
│   ├── tumor_area.py               # Tính diện tích khối u (area_px & area_mm2 chỉ khi có pixel_spacing_mm)
│   ├── ui_contracts.py             # Hợp đồng kiểu dữ liệu thuần Python giữa UI và Backend (clip_box_to_image, protocol)
│   ├── ui_adapter.py               # StudioBackendAdapter: nạp lười đa preset, cô lập lỗi, dựng lại overlay không suy luận lại
│   └── api_server.py               # FastAPI REST API (:8000) phục vụ giao diện Next.js MRI Studio (thư mục web/)
├── configs/
│   └── default.yaml                # Cấu hình siêu tham số thống nhất (Data, ViT Baseline, ViT-LoRA, Auto-Prompt, MedSAM, App Backend)
├── data/                           # [Tuần 1] Tiền xử lý hộp sọ, CLAHE, 3D-to-2D BraTS, EDA & Unified DataLoader
│   ├── skull_crop.py               # Cắt khung sọ tự động (Fixed threshold + findContours) & cân bằng sáng CLAHE
│   ├── build_ds1_ds2.py            # Chuẩn hóa Dataset 1 (Navoneel) & Dataset 2 (indk214)
│   ├── build_ds3.py                # Chuẩn hóa Dataset 3 (BRISC 2025) & khử trùng lặp SHA-256
│   ├── build_dataset.py            # Chuẩn hóa Dataset 4 (BraTS2020 NIfTI 3D -> PNG đa xung FLAIR, T1ce, T2)
│   ├── eda_ds1_ds2.py              # Phân tích thống kê khám phá (EDA) cho DS1 & DS2
│   ├── eda_ds3.py                  # Phân tích thống kê khám phá (EDA) cho DS3
│   ├── eda_brats.py                # Phân tích thống kê khám phá (EDA) cho DS4
│   ├── transforms.py               # Phép biến đổi đồng bộ Ảnh - Mask - Box
│   ├── rasterize_huy_navoneel40.py # [Tuần 5] Chuyển 40 polygon tham chiếu Navoneel-40 sang mask PNG (Huy)
│   ├── prepare_scenario_a_huy.py   # [Tuần 6] Tiền xử lý & lọc trùng pHash/pixel cho Kịch bản A DS2+DS3 -> DS1 (Huy)
│   └── unified_dataset.py          # UnifiedBrainMRIDataset cung cấp đồng thời image_224, image_1024, mask_1024, box_1024
├── dataset/                        # Metadata chuẩn hóa (.json) của 4 bộ dữ liệu
│   ├── ds1_annotations.json
│   ├── ds2_annotations.json
│   ├── ds3_annotations.json
│   └── brats2020_annotations.json
├── models/                         # [Tuần 2, 3, 4 & 5] Kiến trúc Mô hình Cốt lõi
│   ├── vit_baseline.py             # [Tuần 2] ViT Baseline (Linear Probing & Full Fine-tuning)
│   ├── sam_wrappers.py             # [Tuần 2 & 3] SamBoxSegmenter & MedSamBoxSegmenter (hỗ trợ Box & Hybrid Prompt)
│   ├── vit_lora.py                 # [Tuần 3] Kiến trúc ViTLoRA (PEFT LoRA 12 tầng Q, V) & nhánh ViTDetBoxHead (SFP)
│   ├── auto_prompt.py              # [Tuần 3] AutoPromptGenerator (Cơ chế 1: Rollout + LayerCAM; Cơ chế 2: ViTDetBoxHead)
│   ├── medsam_lora.py              # [Tuần 4] MedSamLoRA (đóng băng ViT-B Image/Prompt Encoder, LoRA r=8 Q/V, full Mask Decoder, Box Jittering ±10px)
│   └── cascaded_pipeline.py        # [Tuần 5] Pipeline hợp nhất 2 nhánh (Cắt sọ -> ViT-LoRA Early Exit/Hybrid Prompt -> MedSAM-LoRA -> FP16 + Embedding Cache)
├── utils/                          # Hàm mất mát, Chỉ số đánh giá, Hậu xử lý & Kiểm tra trọng số
│   ├── losses.py                   # Weighted CE & Focal Loss, GIoU + L1 BoxRegressionLoss, SegmentationLoss (0.5 Dice + 0.5 Focal/BCE)
│   ├── metrics.py                  # Tumor/Macro Recall, Mask Dice, Mask IoU, HD95, Box IoU, Pointing Game & Tối ưu ngưỡng τ ∈ [0.35, 0.40]
│   ├── postprocess.py              # [Tuần 5] Hậu xử lý hình thái học (Opening, Closing, Fill Holes, Connected Component) & ánh xạ ngược tọa độ
│   ├── symmetry_filter.py          # [Tuần 6] Prototype Bilateral Symmetry Filtering & chỉ số chất lượng/nhiễu chuyển động MRI (Hải)
│   └── checkpoints.py              # Xác thực MD5 checkpoint SAM & MedSAM
├── engine/                         # Pipeline Huấn luyện, Đánh giá & Suy luận Hợp nhất
│   ├── _common.py                  # Tiện ích dùng chung (seed, validate_device, atomic save/load, remap khóa ViT-LoRA 4.x/5.x)
│   ├── train_vit.py                # Huấn luyện ViT Baseline (Tuần 2)
│   ├── eval_sam.py                 # Đánh giá Zero-shot SAM / MedSAM với Oracle Box (Tuần 2)
│   ├── train_vit_lora.py           # Huấn luyện & đánh giá ViT-LoRA + ViTDetBoxHead + AutoPromptGenerator (Tuần 3)
│   ├── train_vit_lora_huy.py       # Pipeline huấn luyện/đánh giá DS1 (5-Fold CV) & DS2 có resume theo epoch (Tuần 3)
│   ├── train_medsam_lora.py        # Huấn luyện MedSAM-LoRA (r=8) với L_Seg = 0.5 L_Dice + 0.5 L_Focal/BCE & Box Jittering ±10px (Tuần 4)
│   ├── train_medsam_lora_huy.py    # Pipeline MedSAM-LoRA trên DS2 (indk214) & khảo sát Box Padding 0% vs 8% (Huy)
│   ├── train_medsam_lora_bao.py    # Pipeline MedSAM-LoRA trên BraTS2020 & đối sánh Dice/HD95 theo ca với Zero-shot Tuần 2 (Bảo)
│   ├── infer_pipeline.py           # [Tuần 5] CLI suy luận End-to-End & Benchmark FP32 vs FP16 vs Early Exit vs Image Embedding Cache
│   ├── eval_huy_week5.py           # [Tuần 5] Kiểm thử End-to-End trên DS1 (Navoneel, 253 ảnh) & DS2 (indk214, 1.361 ảnh) (Huy)
│   ├── score_huy_week5_gold.py     # [Tuần 5] Chấm Mask Dice / Mask IoU trên 40 ảnh chuẩn Navoneel-40 (Huy)
│   ├── eval_week5_hai.py           # [Tuần 5] Kiểm thử End-to-End BRISC 2025 Test (900) & False Positive Test ảnh no_tumor DS2 + BRISC 2025 (Hải)
│   ├── eval_week5_bao.py           # [Tuần 5] Kiểm thử End-to-End BraTS2020 Test (6.175 lát / 55 ca) & Hardware Profiling FP16 (Bảo)
│   ├── eval_cross_dataset_scenario_a.py # [Tuần 6] Điều phối Kiểm thử Chéo Kịch bản A: Train (DS2+DS3) -> Zero-shot Test DS1 (253 ảnh)
│   └── train_scenario_a_huy.py          # [Tuần 6] Huấn luyện & đánh giá Zero-shot Kịch bản A Indk214 + BRISC 2025 -> Navoneel (Huy)
├── notebooks/                      # Notebook Google Colab sạch output, sẵn sàng chạy GPU
│   ├── Week3_ViT-LoRA_DS12.ipynb                     # [Tuần 3] DS1 (5-Fold CV) & DS2 + Threshold Moving + Localization (Huy)
│   ├── Week3_ViT_LoRA_BRISC2025_Ablation_Colab.ipynb # [Tuần 3] BRISC 2025 Binary/Multiclass + Ablation r ∈ {4,8,16,32} vs Full FT (Hải)
│   ├── Week3_ViT_LoRA_BraTS2020_Colab.ipynb          # [Tuần 3] BraTS2020 3-kênh [FLAIR, T1ce, T2] vs 1-kênh T1ce (Bảo)
│   ├── Week4_MedSAM_LoRA_Colab.ipynb                 # [Tuần 4] Huấn luyện & đánh giá MedSAM-LoRA (r=8, Dice+Focal/BCE, Box Jittering ±10px)
│   ├── Week4_MedSAM_LoRA_DS2_Huy.ipynb               # [Tuần 4] DS2 (indk214) MedSAM-LoRA & khảo sát Box Padding 0% vs 8% (Huy)
│   ├── Week4_MedSAM_LoRA_BRISC2025_Hai_Colab.ipynb   # [Tuần 4] BRISC 2025 theo nhóm bệnh (Glioma/Meningioma/Pituitary) & Ablation Box vs Hybrid (Hải)
│   ├── Week4_MedSAM_LoRA_BraTS2020_Bao_Colab.ipynb   # [Tuần 4] BraTS2020 MedSAM-LoRA & đối sánh Dice/HD95 với Zero-shot Tuần 2 (Bảo)
│   ├── Week5_EndToEnd_Cascaded_Pipeline_Colab.ipynb  # [Tuần 5] Pipeline hợp nhất 2 nhánh End-to-End, FP16, Image Embedding Caching & Hậu xử lý
│   ├── Week5_EndToEnd_FP_Test_BRISC2025_DS2_Hai_Colab.ipynb # [Tuần 5] Kiểm thử End-to-End BRISC 2025 Test (900) & False Positive Test ảnh no_tumor (Hải)
│   ├── Week5_EndToEnd_Profiling_BraTS2020_Bao_Colab.ipynb   # [Tuần 5] Kiểm thử End-to-End BraTS2020 Test (6.175 lát) & FP16 Hardware Profiling (Bảo)
│   ├── Week6_CrossDataset_ScenarioA_Colab.ipynb             # [Tuần 6] Kiểm thử Chéo Kịch bản A chống rò rỉ: Train (DS2+DS3) -> Zero-shot Test DS1 (253 ảnh)
│   └── Week6_FailureCase_4Datasets_BilateralSymmetry_Hai_Colab.ipynb # [Tuần 6] Kiểm định ảnh MRI thật Failure Cases 4 bộ dữ liệu & Bilateral Symmetry Filtering (Hải)
├── eval/                           # Kịch bản Đánh giá, Kiểm định Thống kê (Tuần 2) & Kiểm toán Nhất quán / Ca lỗi (Tuần 6)
│   ├── zeroshot_oracle_eval.py
│   ├── make_ds2_val_split.py
│   ├── analyze_week2.py
│   ├── audit_week6_consistency.py  # [Tuần 6] Kiểm toán nhất quán 20/20 chỉ số Tuần 1-5 & quét mã băm chống rò rỉ liên miền DS1-DS3
│   ├── extract_failure_cases.py    # [Tuần 6] Trích xuất & phân loại tự động 48 ca lỗi điển hình trên cả 4 bộ dữ liệu (DS1-DS4)
│   ├── build_week6_3methods_bao.py # [Tuần 6] Tổng hợp bảng đối sánh định lượng 3 phương pháp (SAM, MedSAM, ViTSAM+LoRA) & Wilcoxon (Bảo)
│   ├── analyze_week6_failure_hai.py # [Tuần 6] Phân tích Failure Cases 4 bộ dữ liệu (u siêu nhỏ, sát não thất, mờ/nhiễu) & demo Bilateral Symmetry (Hải)
│   ├── run_week7_backend_tests.py  # [Tuần 7] Kiểm thử chấp nhận Backend 40 ảnh thật (10/bộ DS1–DS4) + bộ ngoại lệ/stress test (Huy/Bảo/Hải)
│   └── audit_week8_final_crosscheck.py # [Tuần 8] Kiểm tra chéo 100% số liệu Tuần 1–7, liên kết Markdown, placeholder & vệ sinh kho mã nguồn
├── experiments/                    # Kịch bản Thực nghiệm Chi tiết theo Tuần
│   ├── train_vit_baseline.py       # Thực nghiệm ViT Baseline trên DS1 (5-Fold CV) & DS2
│   ├── unsupervised_and_ml_baselines.py # Phân tích Không giám sát (PCA, t-SNE, K-Means) & ML Cổ điển (PCA + SVM / RF vs ViT)
│   ├── vit_data.py                 # Chia tập chống rò rỉ mức pixel (pixel_digest + StratifiedGroupKFold)
│   ├── brisc2025/                  # Thực nghiệm trên BRISC 2025 & Kiểm thử SAM Everything Mode 50 ảnh
│   ├── run_lora_rank_ablation.py   # [Tuần 3] Ablation Study 1: Khảo sát hạng LoRA r ∈ {4, 8, 16, 32}
│   └── generate_week3_hnnq_visuals.py # [Tuần 3] Sinh bộ ảnh kết quả trực quan Tuần 3
├── image/                          # Toàn bộ Ảnh Kết quả Thực nghiệm chia theo từng Tuần
│   ├── tuan1/                      # 18 biểu đồ/lưới ảnh tiền xử lý, EDA & học không giám sát (PCA/t-SNE/K-Means) + 9 ảnh mẫu DS3
│   ├── tuan2/                      # 14 biểu đồ/lưới ảnh ML cổ điển (PCA+SVM/RF), ViT Baseline, Zero-shot MedSAM & 50 ảnh SAM Everything
│   ├── tuan3/                      # Biểu đồ ViT-LoRA & Auto-Prompt Generator (gồm thư mục con huy/)
│   ├── tuan4/                      # Biểu đồ MedSAM-LoRA Tuần 4 (hai/, bao/)
│   ├── tuan5/                      # Biểu đồ Kiểm thử End-to-End, False Positive & FP16 Profiling Tuần 5 (huy/, hai/, bao/)
│   └── tuan6/                      # Biểu đồ Kiểm toán Nhất quán, Đối sánh 3 Phương pháp, Failure Cases & Kịch bản A (bao/, hai/, huy/)
├── reports/                        # Báo cáo, Bảng số liệu (.csv, .json, .md) chia theo từng Tuần
│   ├── tuan1/                      # build_ds1_ds2, build_ds3, build_ds4, eda_ds1_ds2, eda_ds3, eda_ds4
│   ├── tuan2/                      # vit_baseline, brisc2025, week2 (Zero-shot SAM vs MedSAM), unsupervised_ml_baselines
│   ├── tuan3/                      # vit_lora_auto_prompt, vit_lora_huy, vit_lora_hai, vit_lora_bao
│   ├── tuan4/                      # medsam_lora_huy, medsam_lora_hai, medsam_lora_bao
│   ├── tuan5/                      # BAO_CAO_TUAN5.md, huy_ds12/ (+ navoneel40/), hai/, bao/
│   ├── tuan6/                      # BAO_CAO_TUAN6_QUYET.md, bao/, hai/, huy_scenario_a/, master_consistency_audit.json, scenario_a_dedup_audit.json
│   └── tuan7/                      # Kết quả kiểm thử chấp nhận Backend 40 ảnh thật & kiểm thử ngoại lệ (Huy, Bảo, Hải)
└── tests/                          # Bộ Unit Tests tự động (kiểm định toàn bộ pipeline Tuần 1–8)
```

---

## 2. Hình ảnh Kết quả Nổi bật theo Từng Tuần (`image/`)

### Tuần 1 (`image/tuan1/`) — Chuẩn hóa 4 Bộ dữ liệu & Phân tích Khám phá (EDA)
- [fig1_multi_dataset_preprocessing_flowchart.png](image/tuan1/fig1_multi_dataset_preprocessing_flowchart.png): Sơ đồ khối quy trình tiền xử lý đa bộ dữ liệu (Cắt hộp sọ + CLAHE + Chuẩn hóa đa xung BraTS2020).
- [fig2_four_datasets_class_distribution.png](image/tuan1/fig2_four_datasets_class_distribution.png): Phân bố các lớp bệnh lý trên 4 bộ dữ liệu (`DS1` – `DS4`).
- [ds1_ds2_check_samples.png](image/tuan1/ds1_ds2_check_samples.png), [ds3_check_samples.png](image/tuan1/ds3_check_samples.png), [ds4_check_samples.png](image/tuan1/ds4_check_samples.png): Minh họa trực quan kết quả cắt hộp sọ, tăng tương phản CLAHE và hộp giới hạn chuẩn.
- [fig4_unsupervised_pca_tsne_kmeans.png](image/tuan1/fig4_unsupervised_pca_tsne_kmeans.png): Phân tích học không giám sát giảm chiều tuyến tính (`PCA`), đa tạp phi tuyến (`t-SNE`) và phân cụm `K-Means` trên `BRISC 2025` cùng độ lệch miền liên bộ dữ liệu (`DS1` – `DS4`).

### Tuần 2 (`image/tuan2/`) — Học máy Cổ điển (`PCA + SVM / RF`), ViT Baseline, Zero-shot SAM vs MedSAM & SAM Everything Mode
- [fig_classical_ml_vs_vit_comparison.png](image/tuan2/fig_classical_ml_vs_vit_comparison.png) & báo cáo [BAO_CAO_PCA_TSNE_KMEANS_SVM_RF.md](reports/tuan2/unsupervised_ml_baselines/BAO_CAO_PCA_TSNE_KMEANS_SVM_RF.md): Đối sánh các mô hình học máy cổ điển kết hợp giảm chiều (`PCA + Random Forest`, `PCA + SVM RBF`) với `ViT Baseline` (Tuần 2) và `ViT-LoRA (r = 8)` (Tuần 3) trên `BRISC 2025` và `DS1 (5-Fold CV)`.
- [vit_ds1_full_finetune_loss.png](image/tuan2/vit_ds1_full_finetune_loss.png) & [vit_ds2_learning_curves.png](image/tuan2/vit_ds2_learning_curves.png): Bằng chứng thực nghiệm về hiện tượng Overfitting trên DS1 khi Full Fine-tuning và giới hạn độ nhạy khi Linear Probing (`Tumor Recall = 81,29%` trên DS1; `Macro Recall 4 lớp = 80,21%` trên DS2 và `82,75%` trên DS3, đều `< 88%`).
- [medsam_oracle_box_brisc2025_qualitative_grid.png](image/tuan2/medsam_oracle_box_brisc2025_qualitative_grid.png) & [zeroshot_sam_vs_medsam_dice_boxplot.png](image/tuan2/zeroshot_sam_vs_medsam_dice_boxplot.png): Đánh giá Zero-shot MedSAM (`medsam_vit_b.pth`) và SAM gốc với hộp chuẩn (`Oracle Box`) theo `Mask Dice`, `Mask IoU` và `HD95` trên DS2, DS3, DS4.
- [sam_everything_summary_figure.png](image/tuan2/sam_everything_summary_figure.png): Kiểm thử `SAM Everything Mode` trên 50 ảnh chứng minh `89,77%` mask tự động bắt nhầm xương sọ và mô não lành khi thiếu nhánh định vị ViT.

### Tuần 3 (`image/tuan3/`) — Kiến trúc `ViT-LoRA` & Bộ Tự sinh Lời nhắc (`Auto-Prompt Generator`)
- [fig1_lora_params_and_training_curves.png](image/tuan3/fig1_lora_params_and_training_curves.png): Đối sánh tham số LoRA $r \in \{4, 8, 16, 32\}$ (`r=8` chỉ chiếm `0,34%` backbone; tổng tham số `< 1%`) và hội tụ `Focal Loss (ε=0.05)` + `GIoU + L1 Box Loss`.
- [fig2_mechanism1_rollout_layercam_ds1.png](image/tuan3/fig2_mechanism1_rollout_layercam_ds1.png): Cơ chế (1) kết hợp `Attention Rollout + LayerCAM` + Lọc viền sọ sinh `Hybrid Prompt` trên Dataset 1 (`Navoneel`).
- [fig3_mechanism2_vitdet_box_head_ds2_ds3_ds4.png](image/tuan3/fig3_mechanism2_vitdet_box_head_ds2_ds3_ds4.png): Minh họa trực quan Cơ chế (2) `ViTDetBoxHead` dẫn đường cho Zero-shot `MedSAM` trên các lát cắt đại diện của DS2 (`Mask Dice = 93,86%`), DS3 (`Mask Dice = 87,31%`), DS4 (`Mask Dice = 78,24%`).

### Tuần 4 (`reports/tuan4/` & `image/tuan4/`) — Tinh chỉnh `MedSAM-LoRA (r = 8)` trên DS2, DS3 & DS4
- **DS2 (`indk214`) — Thái Văn Huy:** Báo cáo [reports/tuan4/medsam_lora_huy/BAO_CAO_TUAN4.md](reports/tuan4/medsam_lora_huy/BAO_CAO_TUAN4.md), biểu đồ [learning_and_padding.png](reports/tuan4/medsam_lora_huy/results/learning_and_padding.png) & notebook [Week4_MedSAM_LoRA_DS2_Huy.ipynb](notebooks/Week4_MedSAM_LoRA_DS2_Huy.ipynb) (khảo sát Box Padding `0%` vs `8%`).
- **DS3 (`BRISC 2025`) — Nguyễn Thanh Hải:** Báo cáo [reports/tuan4/medsam_lora_hai/BAO_CAO_TUAN4.md](reports/tuan4/medsam_lora_hai/BAO_CAO_TUAN4.md), notebook [Week4_MedSAM_LoRA_BRISC2025_Hai_Colab.ipynb](notebooks/Week4_MedSAM_LoRA_BRISC2025_Hai_Colab.ipynb) và các biểu đồ [fig1_medsam_lora_training_curves.png](image/tuan4/hai/fig1_medsam_lora_training_curves.png), [fig2_per_class_tumor_comparison.png](image/tuan4/hai/fig2_per_class_tumor_comparison.png), [fig3_prompt_ablation_box_vs_hybrid.png](image/tuan4/hai/fig3_prompt_ablation_box_vs_hybrid.png), [fig4_qualitative_box_vs_hybrid_grid.png](image/tuan4/hai/fig4_qualitative_box_vs_hybrid_grid.png).
- **DS4 (`BraTS2020`) — Lâm Gia Bảo:** Báo cáo [reports/tuan4/medsam_lora_bao/BAO_CAO_TUAN4.md](reports/tuan4/medsam_lora_bao/BAO_CAO_TUAN4.md) (`Case Mask Dice = 89,46%` vs `76,64%`, thắng `55/55` ca; `HD95 = 21,28 px` vs `39,99 px`), notebook [Week4_MedSAM_LoRA_BraTS2020_Bao_Colab.ipynb](notebooks/Week4_MedSAM_LoRA_BraTS2020_Bao_Colab.ipynb) và biểu đồ [training_curves.png](image/tuan4/bao/training_curves.png), [week4_dice_hd95_comparison.png](image/tuan4/bao/week4_dice_hd95_comparison.png), [week4_qualitative_brats_grid.png](image/tuan4/bao/week4_qualitative_brats_grid.png).

### Tuần 5 (`models/cascaded_pipeline.py` & `reports/tuan5/`) — Hợp nhất Pipeline Hai Nhánh, Kiểm thử End-to-End, False Positive & FP16 Profiling
- **Kiến trúc Pipeline Hợp nhất — Huỳnh Nguyễn Nhân Quyết:** Báo cáo [reports/tuan5/BAO_CAO_TUAN5.md](reports/tuan5/BAO_CAO_TUAN5.md) & notebook [Week5_EndToEnd_Cascaded_Pipeline_Colab.ipynb](notebooks/Week5_EndToEnd_Cascaded_Pipeline_Colab.ipynb) — luồng hợp nhất Cắt sọ + CLAHE → `ViT-LoRA` (ngắt sớm `No Tumor`, tự sinh `Hybrid/Box Prompt` khi có u) → `MedSAM-LoRA` → Hậu xử lý hình thái học + tối ưu `FP16` và `ImageEmbeddingCache`.
- **End-to-End `DS1 (Navoneel)` & `DS2 (indk214)` + `Navoneel-40` — Thái Văn Huy:** Báo cáo [reports/tuan5/huy_ds12/README.md](reports/tuan5/huy_ds12/README.md) (`DS2`: `Tumor Recall = 99,81%`, `End-to-End Mask Dice = 76,81%`; `DS1`: `Tumor Recall = 95,48%`, `Navoneel-40 Mask Dice = 59,18%`) & biểu đồ [tong_hop.png](image/tuan5/huy/tong_hop.png), [vi_du_indk214.png](image/tuan5/huy/vi_du_indk214.png).
- **End-to-End `DS3 (BRISC 2025)` & False Positive Test (`DS2 + BRISC 2025`) — Nguyễn Thanh Hải:** Báo cáo [reports/tuan5/hai/BAO_CAO_TUAN5_HAI.md](reports/tuan5/hai/BAO_CAO_TUAN5_HAI.md) (`End-to-End Mask Dice = 83,86%`, `Tumor Recall = 99,58%`; `Specificity no_tumor = 98,34%` trên BRISC và `96,81%` trên DS2 Test), notebook [Week5_EndToEnd_FP_Test_BRISC2025_DS2_Hai_Colab.ipynb](notebooks/Week5_EndToEnd_FP_Test_BRISC2025_DS2_Hai_Colab.ipynb) và biểu đồ [fig1_e2e_brisc2025_overview.png](image/tuan5/hai/fig1_e2e_brisc2025_overview.png), [fig2_e2e_per_class_metrics.png](image/tuan5/hai/fig2_e2e_per_class_metrics.png), [fig3_fp_notumor_threshold_sweep.png](image/tuan5/hai/fig3_fp_notumor_threshold_sweep.png).
- **End-to-End `DS4 (BraTS2020)` & FP16 Hardware Profiling — Lâm Gia Bảo:** Báo cáo [reports/tuan5/bao/BAO_CAO_TUAN5_BAO.md](reports/tuan5/bao/BAO_CAO_TUAN5_BAO.md) (`Case Mask Dice = 84,16%` TP / `79,80%` All Tumor; `Pure FP16` giảm `48,56%` Peak VRAM còn `1.595 MB`, `Clinical Mix = 212,53 ms/lát`), notebook [Week5_EndToEnd_Profiling_BraTS2020_Bao_Colab.ipynb](notebooks/Week5_EndToEnd_Profiling_BraTS2020_Bao_Colab.ipynb) và biểu đồ [fig1_e2e_brats2020_overview.png](image/tuan5/bao/fig1_e2e_brats2020_overview.png), [fig2_fp16_hardware_profiling.png](image/tuan5/bao/fig2_fp16_hardware_profiling.png), [fig3_threshold_tradeoff_curve.png](image/tuan5/bao/fig3_threshold_tradeoff_curve.png), [fig4_e2e_qualitative_grid.png](image/tuan5/bao/fig4_e2e_qualitative_grid.png).

### Tuần 6 (`eval/`, `reports/tuan6/` & `image/tuan6/`) — Kiểm thử Chéo (Kịch bản A), Đối sánh 3 Phương pháp, Kiểm toán Nhất quán & Phân tích Failure Cases 4 Bộ dữ liệu
- **Điều phối & Kiểm toán Toàn bộ Số liệu Tuần 1–5 — Huỳnh Nguyễn Nhân Quyết:** Báo cáo [reports/tuan6/BAO_CAO_TUAN6_QUYET.md](reports/tuan6/BAO_CAO_TUAN6_QUYET.md) (`20/20` phép tái tính toán từ raw CSV đạt `PASS`, kiểm tra rò rỉ liên miền `15.468` ảnh `DS1–DS3` phát hiện `0` trùng pixel tuyệt đối & `1` cận trùng `dHash`), bảng tổng hợp [master_3methods_baseline_table.csv](reports/tuan6/master_3methods_baseline_table.csv), danh mục ca lỗi [failure_cases_top_index.csv](reports/tuan6/failure_cases_top_index.csv), notebook [Week6_CrossDataset_ScenarioA_Colab.ipynb](notebooks/Week6_CrossDataset_ScenarioA_Colab.ipynb), và biểu đồ [fig1_master_progression_week2_to_week5.png](image/tuan6/fig1_master_progression_week2_to_week5.png), [fig2_cross_dataset_failure_overview.png](image/tuan6/fig2_cross_dataset_failure_overview.png).
- **Tổng hợp Đối sánh Định lượng 3 Phương pháp (`SAM gốc`, `MedSAM`, `ViTSAM+LoRA`) — Lâm Gia Bảo:** Báo cáo [reports/tuan6/bao/BAO_CAO_TUAN6_BAO.md](reports/tuan6/bao/BAO_CAO_TUAN6_BAO.md) (5 bảng CSV chuẩn hóa `table1`–`table5`, khớp mẫu 1–1 `329/329` DS2 & `9/9` kiểm định Wilcoxon ghép cặp `p < 10⁻⁷`, phân tích khoảng cách `Oracle → E2E` và hiệu năng FP16 trên `VGA 8 GB VRAM`), script [build_week6_3methods_bao.py](eval/build_week6_3methods_bao.py), và biểu đồ [fig1_3methods_overall_dice_iou_hd95.png](image/tuan6/bao/fig1_3methods_overall_dice_iou_hd95.png), [fig2_per_class_and_localization_gap.png](image/tuan6/bao/fig2_per_class_and_localization_gap.png), [fig3_screening_fp_and_hardware_efficiency.png](image/tuan6/bao/fig3_screening_fp_and_hardware_efficiency.png).
- **Phân tích Failure Cases 4 Bộ dữ liệu & Hướng phát triển Bilateral Symmetry Filtering — Nguyễn Thanh Hải:** Báo cáo [reports/tuan6/hai/BAO_CAO_TUAN6_HAI.md](reports/tuan6/hai/BAO_CAO_TUAN6_HAI.md) (phân tích `8.689` mẫu trên `DS1–DS4`: u siêu nhỏ `<1,5%`, u sát não thất / `FP` vùng đường giữa, và sai lệch biên / mờ nhiễu; kiểm định ảnh MRI thật `295` lát trên Colab; cài đặt prototype [symmetry_filter.py](utils/symmetry_filter.py) kèm `Midline Guard`), notebook [Week6_FailureCase_4Datasets_BilateralSymmetry_Hai_Colab.ipynb](notebooks/Week6_FailureCase_4Datasets_BilateralSymmetry_Hai_Colab.ipynb), và biểu đồ [fig1_4datasets_failure_taxonomy.png](image/tuan6/hai/fig1_4datasets_failure_taxonomy.png), [fig2_tiny_vs_midline_quantitative.png](image/tuan6/hai/fig2_tiny_vs_midline_quantitative.png), [fig3_bilateral_symmetry_concept_and_demo.png](image/tuan6/hai/fig3_bilateral_symmetry_concept_and_demo.png), [fig4_real_mri_failure_grid_3categories.png](image/tuan6/hai/fig4_real_mri_failure_grid_3categories.png).
- **Thực nghiệm Kiểm thử Chéo Kịch bản A (`Indk214 + BRISC 2025 → Navoneel`) — Thái Văn Huy:** Báo cáo [reports/tuan6/huy_scenario_a/README.md](reports/tuan6/huy_scenario_a/README.md) (huấn luyện mới `ViT-LoRA` trên hai bộ nguồn sau lọc rò rỉ, chấm Zero-shot độc lập trên toàn bộ `253` ảnh `Navoneel`: `ROC-AUC = 0,9053`, `AP = 0,9418`), script [prepare_scenario_a_huy.py](data/prepare_scenario_a_huy.py) & [train_scenario_a_huy.py](engine/train_scenario_a_huy.py), và biểu đồ [navoneel_zero_shot.png](image/tuan6/huy/navoneel_zero_shot.png).

### Tuần 7 (`app/`, `eval/run_week7_backend_tests.py` & `reports/tuan7/`) — Đóng gói Backend Suy luận Tự động, Tính Diện tích Khối u & Kiểm thử Hệ thống
- **Backend Suy luận Tự động & Diện tích Khối u — Huỳnh Nguyễn Nhân Quyết:** [app/inference_service.py](app/inference_service.py) (chế độ Tự động hoàn toàn chuẩn 3 khung kết nối giao diện, khóa luồng `threading.RLock`, xử lý đường dẫn Unicode Windows & mã lỗi có cấu trúc), [app/tumor_area.py](app/tumor_area.py) (tính `area_px` và `area_mm2` có hiệu chuẩn `pixel_spacing_mm`, trả `None` khi chưa hiệu chuẩn).
- **Giao diện Web 3 Tab Next.js + FastAPI (Fresh Pastel Green & Pink Studio) — Nguyễn Phước Hoàng Quân:** [app/api_server.py](app/api_server.py), [app/ui_adapter.py](app/ui_adapter.py), [app/ui_contracts.py](app/ui_contracts.py), thư mục `web/` (3 tab: **Workspace** vừa khít `100vh` kèm **Song song / Overlay / Thanh kéo So sánh Trước-Sau**, **Zoom/Pan**, **LayerCAM Heatmap thật** & xuất **Overlay/Mask PNG + JSON**; **Lịch sử & So sánh**; **Mô hình & Preset**) và bộ kiểm thử API [tests/test_week7_api_server.py](tests/test_week7_api_server.py).
- **Kiểm thử Chấp nhận 40 Ảnh thật (`DS1–DS4`) & 16 Tình huống Ngoại lệ — Thái Văn Huy, Lâm Gia Bảo, Nguyễn Thành Hải:** Báo cáo [BAO_CAO_TUAN7_BACKEND.md](reports/tuan7/BAO_CAO_TUAN7_BACKEND.md), script [eval/run_week7_backend_tests.py](eval/run_week7_backend_tests.py) và dữ liệu gốc [week7_backend_acceptance.json](reports/tuan7/week7_backend_acceptance.json), [week7_backend_acceptance.csv](reports/tuan7/week7_backend_acceptance.csv), [week7_edge_cases.csv](reports/tuan7/week7_edge_cases.csv) — đạt **`40/40` hợp đồng PASS** trên ảnh Test thực tế (`DS2` `10/10` phát hiện & Mean Dice `0,7861`, `DS3` `10/10` & Mean Dice `0,8299`, `DS4` `10/10` & Mean Dice `0,8403` với trọng số `medsam_lora` có hiệu chuẩn `1,0×1,0 mm²`, Warm Cache Hit tăng tốc `15,66×–27,88×`) và **`16/16` tình huống ngoại lệ/stress test PASS** (`no_tumor`, tệp hỏng, `1×1`–`4096×4096`, `10000×10000` bomb guard, `uint16/NaN/Inf`, đường dẫn tiếng Việt Unicode).

### Tuần 8 (`eval/audit_week8_final_crosscheck.py` & `tests/test_week8_deliverables.py`) — Kiểm tra Chéo 100% Số liệu & Liên kết
- **Kiểm tra Chéo Tự động — Huy, Bảo, Hải & Quyết:** Script [eval/audit_week8_final_crosscheck.py](eval/audit_week8_final_crosscheck.py) tái tính toán độc lập số liệu từ raw CSV/JSON Tuần 2–7, kiểm định liên kết Markdown, placeholder và vệ sinh tài liệu cùng bộ test [tests/test_week8_deliverables.py](tests/test_week8_deliverables.py).

---

## 3. Quy ước Thuật ngữ Chỉ số Đánh giá (Phân biệt Tránh Nhầm lẫn)

| Nhóm Nhiệm vụ | Tên Chỉ số Chuẩn trong Repo | Định nghĩa Chính xác & Phạm vi Áp dụng |
| :--- | :--- | :--- |
| **Sàng lọc Nhị phân (Nhánh 1)** | **`Tumor Recall` (`Sensitivity` / Độ nhạy có u)** | Tỷ lệ phát hiện đúng ca có khối u $\frac{TP}{TP + FN}$ khi gộp mọi loại u thành lớp dương (`P(Tumor) = 1 - P(No Tumor)`). Dùng cho mục tiêu an toàn lâm sàng **`> 95%`** và cổng `Early Exit`. |
| **Phân loại Đa lớp (Nhánh 1)** | **`Macro Recall`, `Macro F1`, `Macro ROC-AUC (OvR)`** | Trung bình cộng đều trên **4 lớp bệnh lý** (`No Tumor`, `Glioma`, `Meningioma`, `Pituitary`). Phản ánh năng lực phân biệt đúng tên từng loại u (khắt khe hơn `Tumor Recall`). |
| **Phân loại Nhị phân (`DS1`)** | **`Tumor F1`, `Tumor Precision`, `Binary ROC-AUC`** | Chỉ số tính trên lớp dương (`Tumor`) trong bài toán 2 lớp `Có u / Không u` (`5-Fold CV` trên Dataset 1 `Navoneel`). |
| **Định vị Khung (Nhánh 1)** | **`Box IoU` (`Mean Box IoU`, `Box IoU@0.50`)** | Độ chồng lấp hình chữ nhật giữa **Hộp dự đoán** `[x1, y1, x2, y2]` của `ViTDetBoxHead`/Heatmap và **Hộp chuẩn GT** — *không phải* `Mask IoU` phân vùng. |
| **Phân vùng Khối u (Nhánh 2)** | **`Mask Dice`, `Mask IoU`, `HD95 (px)`** | Độ chồng lấp diện tích mặt nạ pixel khối u (`Mask Dice`, `Mask IoU`) và sai số khoảng cách đường viền phân vị 95% (`HD95`). Trên `BraTS2020`, phân biệt rõ trung bình **theo ca bệnh (`Case-level`)** và **theo lát cắt (`Slice-level`)**. |
| **Chế độ Đánh giá Nhánh 2** | **`Oracle Box` vs. `End-to-End Auto-Box`** | `Oracle Box` dùng hộp chuẩn từ bác sĩ để đo năng lực thuần của `MedSAM-LoRA`; `End-to-End Auto-Box` dùng hộp tự sinh từ `ViT-LoRA` để đo hiệu năng toàn hệ thống thực tế. |

---

## 4. Hướng dẫn Chạy Kiểm thử, Huấn luyện & Suy luận (Google Colab / Linux)

```bash
# 1. Chạy toàn bộ bộ kiểm thử tự động (Unit Tests Tuần 1–8)
python -m unittest discover -s tests -v

# 2. Huấn luyện ViT-LoRA (r=8, α=16) + ViTDetBoxHead trên toàn bộ hệ thống đa bộ dữ liệu (DS1, DS2, DS3, DS4)
python -m engine.train_vit_lora --datasets all --lora-r 8 --lora-alpha 16 --loss focal --label-smoothing 0.05 --eval-medsam --out runs/vit_lora_all

# 3. Huấn luyện 5-Fold Cross-Validation trên Dataset 1 (Navoneel - Cơ chế 1: Attention Rollout + LayerCAM)
python -m engine.train_vit_lora --datasets navoneel --task binary --no-box-head --cv-5fold --epochs 15 --out runs/vit_lora_ds1

# 4. Đánh giá Zero-shot SAM vs MedSAM với Oracle Box trên các bộ dữ liệu có nhãn Mask (DS2, DS3, DS4)
python -m engine.eval_sam --datasets indk214 brisc2025 brats2020 --split test --out runs/eval_sam_all

# 5. Huấn luyện MedSAM-LoRA (r=8, α=16, L_Seg = 0.5 L_Dice + 0.5 L_Focal/BCE, Box Jittering ±10px) — Tuần 4
python -m engine.train_medsam_lora --datasets brisc2025 --lora-r 8 --lora-alpha 16 --loss-mode focal --box-jitter 10 --prompt-mode box --amp --out runs/medsam_lora_ds3_box
python -m engine.train_medsam_lora --datasets brisc2025 --lora-r 8 --lora-alpha 16 --loss-mode focal --box-jitter 10 --prompt-mode hybrid --amp --out runs/medsam_lora_ds3_hybrid

# 6. Chạy Pipeline hợp nhất End-to-End & Benchmark FP16 + Early Exit + Image Embedding Caching — Tuần 5
python -m engine.infer_pipeline \
    --vit-ckpt /content/drive/MyDrive/BrainTumorDetect/checkpoints/best_lora.pt \
    --medsam-ckpt /content/BrainTumorDetect/checkpoints/medsam_vit_b.pth \
    --medsam-lora-ckpt /content/drive/MyDrive/BrainTumorDetect/checkpoints/best_medsam_lora.pt \
    --ann dataset/ds3_annotations.json --split test --limit 60 --benchmark \
    --out /content/drive/MyDrive/BrainTumorDetect/week5_end2end_pipeline

# 7. Chạy Phân tích Không giám sát (PCA + t-SNE + K-Means) & Đối sánh Học máy Cổ điển (PCA + SVM / RF vs ViT)
python -m experiments.unsupervised_and_ml_baselines \
    --feature-mode radiomic \
    --out-dir reports/tuan2/unsupervised_ml_baselines \
    --fig-unsup image/tuan1/fig4_unsupervised_pca_tsne_kmeans.png \
    --fig-ml image/tuan2/fig_classical_ml_vs_vit_comparison.png

# 8. Kiểm thử End-to-End BRISC 2025 Test (900 mẫu) & False Positive Test ảnh no_tumor (DS2 + BRISC 2025) — Tuần 5 (Hải)
python -m engine.eval_week5_hai \
    --vit-ckpt /content/drive/MyDrive/ProjectAI/Hai/multiclass/loss_best.pth \
    --medsam-ckpt /content/BrainTumorDetect/checkpoints/medsam_vit_b.pth \
    --medsam-lora-ckpt /content/drive/MyDrive/BrainTumorDetect_Week4_Hai/medsam_lora_brisc2025_r8_box/best_medsam_lora.pt \
    --fp-ds2-all \
    --out /content/drive/MyDrive/BrainTumorDetect_Week5_Hai

# 9. Kiểm thử End-to-End BraTS2020 Test (6.175 lát / 55 ca) & Hardware Profiling FP16 — Tuần 5 (Bảo)
python -m engine.eval_week5_bao \
    --ann dataset/brats2020_annotations.json \
    --vit-ckpt /content/drive/MyDrive/BrainTumorDetect/week3_brats/best_vit_lora.pt \
    --medsam-ckpt /content/BrainTumorDetect/checkpoints/medsam_vit_b.pth \
    --medsam-lora-ckpt /content/drive/MyDrive/BrainTumorDetect/week4_medsam_lora_brats/best_medsam_lora.pt \
    --out /content/drive/MyDrive/BrainTumorDetect/week5_brats_profiling

# 10. Kiểm toán Tính Nhất quán Số liệu, Trích xuất Ca lỗi & Kiểm thử Chéo Kịch bản A — Tuần 6 (Quyết)
python -m eval.audit_week6_consistency
python -m eval.extract_failure_cases
python -m engine.eval_cross_dataset_scenario_a \
    --train-combined --dedup-audit reports/tuan6/scenario_a_dedup_audit.json \
    --epochs 15 --batch-size 32 --primary-tau 0.35 --amp \
    --out-dir /content/drive/MyDrive/BrainTumorDetect/week6_scenario_a

# 11. Tổng hợp đối sánh định lượng 3 phương pháp (SAM gốc, MedSAM, ViTSAM+LoRA) — Tuần 6 (Bảo)
python -m eval.build_week6_3methods_bao
python -m unittest tests.test_week6_bao_comparison -v

# 12. Phân tích Failure Cases 4 Bộ dữ liệu & Prototype Bilateral Symmetry Filtering — Tuần 6 (Hải)
python -m eval.analyze_week6_failure_hai
python -m unittest tests.test_week6_hai_failure_symmetry -v

# 13. Kiểm thử Chéo Kịch bản A (Indk214 + BRISC 2025 -> Navoneel 253 ảnh) — Tuần 6 (Huy)
python -m data.prepare_scenario_a_huy --indk-root <indk-root> --indk-annotations <week3-ds2-annotations.json> --brisc-root <brisc-root> --navoneel-root <navoneel-root> --out runs/huy_week6/prepared
python -m engine.train_scenario_a_huy train --prepared runs/huy_week6/prepared --out runs/huy_week6/train --epochs 5 --batch-size 20
python -m engine.train_scenario_a_huy evaluate --checkpoint runs/huy_week6/train/best_adapter.pt --navoneel <navoneel-root> --out runs/huy_week6/test

# 14. Tải/kiểm tra MD5 trọng số nền tảng SAM & MedSAM
python -m utils.checkpoints --verify

# 15. Kiểm thử Chấp nhận Backend Tuần 7 (40 ảnh thật DS1–DS4 + Bộ ngoại lệ) — Huy, Bảo, Hải
python -m eval.run_week7_backend_tests

# 15b. Khởi chạy Giao diện Web 3 Tab MRI Studio (Next.js + FastAPI, chế độ Auto-Only) — Tuần 7
.\web\start_studio.ps1
# Hoặc chạy riêng:
python -m app.api_server --host 127.0.0.1 --port 8000 --preset brisc2025 --device cpu --local-files-only

# 16. Kiểm tra Chéo 100% Số liệu, Liên kết & Vệ sinh Tài liệu Tuần 8 — Huy, Bảo, Hải & Quyết
python -m eval.audit_week8_final_crosscheck --strict
```
