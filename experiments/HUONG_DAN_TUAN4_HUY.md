# Tuần 4 — Thái Văn Huy (23130068)

**Lượt MRI đã hoàn tất 28/11/2026:** 14 epoch, best epoch 9, padding chọn 0%;
Dice test tự động 0,7725. Xem `reports/tuan4/medsam_lora_huy/BAO_CAO_TUAN4.md`
và `results/`. Các bước dưới đây phục vụ tái lập; không cần train lại để nộp Git.

**Lượt MRI đã hoàn tất 28/11/2026:** 14 epoch, best epoch 9, padding chọn 0%;
Dice test tự động 0,7725. Xem `reports/tuan4/medsam_lora_huy/BAO_CAO_TUAN4.md`
và `results/`. Các bước dưới đây phục vụ tái lập; không cần train lại để nộp Git.

Huấn luyện/đánh giá MedSAM-LoRA trên **indk214 — Brain Tumor Dataset:
Segmentation & Classification**, khảo sát Box Padding **0% và 8%**.

## 1. Nền tảng đã hoàn tất

PR #9 tuần 3 đã merge vào `dev`. Kết quả thực nghiệm đã lưu trong
`reports/tuan3/vit_lora_huy/`:

| Chỉ số | Kết quả tuần 3 |
|---|---:|
| DS1 5-fold, Recall sau chọn ngưỡng | 95,48% — chưa vượt 96% |
| DS2 Recall có u | 99,73% |
| DS2 Accuracy 4 lớp | 98,35% |
| DS2 Mean Box IoU | 0,6261 |
| DS2 Pointing Game Accuracy | 78,72% |

Không sửa kết quả tuần 3 hoặc train lại ViT để làm tuần 4. Dùng checkpoint ViT DS2
`loss_best.pth` (best epoch 102) và `threshold_selection.json` đã có trên Drive.

`dev` tại snapshot `8337cf4` đã có `models/medsam_lora.py`,
`engine/train_medsam_lora.py`, loss segmentation và notebook MedSAM của nhóm.
Phần Huy bổ sung thí nghiệm DS2/padding riêng, không sửa những file dùng chung này.

## 2. File bổ sung

| File | Nội dung |
|---|---|
| `data/medsam_huy_week4.py` | Đọc cặp MRI/mask; kiểm tra split/nhóm ảnh trùng, fingerprint ảnh/mask; augmentation đồng bộ |
| `models/medsam_lora_huy.py` | Gradient checkpointing cho kiến trúc MedSAM-LoRA dùng chung; giải mã đúng từng ảnh |
| `engine/train_medsam_lora_huy.py` | Export hộp ViT gốc, probe GPU, train/resume, so sánh padding và baseline |
| `notebooks/Week4_MedSAM_LoRA_DS2_Huy.ipynb` | Chạy bằng Colab cloud hoặc local runtime Windows |
| `experiments/requirements-huy-week4.txt` | Dùng lại môi trường tuần 3, bổ sung `segment-anything==1.0` |
| `tests/test_huy_week4.py` | Kiểm tra hình học, SAM forward/backward, resume, detector miss, chọn padding và đồng bộ |
| `reports/tuan4/medsam_lora_huy/README.md` | Trạng thái đã hoàn tất, liên kết báo cáo và kết quả MRI thực tế |

## 3. Cách chạy trên máy đã dùng tuần 3

### Bước 1 — Mở notebook

Source ZIP và notebook nằm trong **`Huy/tuan4`** trên Drive. Giữ Google Drive for
desktop hoạt động để thư mục này xuất hiện trong File Explorer.

Nếu Jupyter cũ còn chạy, mở notebook tuần 4 trên Colab và chọn **Connect to a local
runtime**, dùng lại URL có token của Jupyter. Nếu đã tắt, mở Anaconda Prompt:

```bat
conda activate braintumor_tuan3
python -m notebook --no-browser --ip=127.0.0.1 --port=8888 --ServerApp.port_retries=0 --ServerApp.allow_origin=https://colab.research.google.com --ServerApp.allow_credentials=True
```

Không đóng terminal này khi notebook đang chạy. Chỉ dùng URL/token của server trên
máy mình; không đưa token lên Git hoặc gửi công khai.

### Bước 2 — Chạy kiểm tra lần đầu

Để cấu hình mặc định:

```python
RUN_TRAIN = False
RUN_EVALUATE = False
RUN_PROBE = True
```

Chạy **Run all**. Notebook tự tìm thư mục `Huy/tuan3` đã đồng bộ, giải nén ZIP mới
vào `Downloads/BrainTumorDetect_Huy_week4/BrainTumorDetect` và dùng lại
`Downloads/BrainTumorDetect_Huy_week3/BrainTumorDetect/dataset/huy_week3`.
Thư mục tuần 4 là thư mục mới do notebook tạo; không phải đường dẫn của tuần 3.

Các bước: cài thư viện → xác nhận CUDA/GPU → xác nhận 1534/329/329 cặp mask →
kiểm tra offline → tải MedSAM chuẩn → chạy 8 bước train để đo VRAM/tốc độ → xuất
658 hộp ViT chưa padding. Chưa train dài trong lượt đầu.

`hardware_probe.json` phải có `passed: true`. Nếu hết VRAM, không chạy mục train.
Probe giữ nguyên ảnh 1024×1024 và LoRA trên image encoder; không tự đổi sang một
mô hình khác để che lỗi bộ nhớ. Kết quả probe không phải chỉ số đánh giá mô hình.

### Bước 3 — Train và đánh giá

Sau khi probe thành công, đổi ở ô cấu hình:

```python
RUN_TRAIN = True
RUN_EVALUATE = True
RUN_PROBE = False  # chỉ khi vẫn dùng đúng GPU/cấu hình đã probe
```

Chạy lại từ trên xuống. Tối đa 15 epoch, patience 5, AdamW, cosine learning rate,
batch 1, gradient accumulation 8, AMP và gradient checkpointing. Không cần chạy
lại `data.prepare_huy_week3` trên máy local nếu dữ liệu đã có.

Khi bị ngắt, giữ nguyên source/config, chạy lại notebook: tự resume từ
`loss_latest.pth` của epoch hoàn tất gần nhất. Batch đang dở sẽ được chạy lại.
Checkpoint lưu optimizer, scheduler, AMP scaler, RNG, counter early stopping và
bản model tốt nhất; không chỉ nạp trọng số rồi khởi tạo lại quá trình tối ưu.
Đổi source/data/LR/batch/epochs trong cùng run sẽ bị chặn để tránh trộn thí nghiệm.
Muốn thí nghiệm khác, dùng `RUN_DIR` và `SYNC_DIR` mới.

### Bước 4 — Kiểm tra output thực tế

Trong `Huy/tuan4/medsam_lora_ds2` cần có:

- `hardware_probe.json`, `data_manifest.json`, `raw_vit_prompts.json`, `config.json`.
- `loss_best.pth`, `loss_latest.pth`, `history.csv`, `training_complete.json`.
- `padding_selection.json`: quyết định lấy trên validation, chốt trước test.
- `segmentation_predictions.csv`: 5264 dòng = 658 ảnh × 2 mô hình × 2 kiểu hộp × 2 padding.
- `evaluation_summary.json`: 16 nhóm mô hình/split/kiểu hộp/padding, mỗi nhóm 329 ảnh.
- `learning_and_padding.png`, log train/evaluate.

`auto` dùng hộp ViT, gồm cả trường hợp detector bỏ sót (mask rỗng, Dice/IoU=0).
`oracle_gt` dùng hộp từ mask thật, chỉ làm tham chiếu, không gọi là kết quả tự động.
HD95 không xác định khi chỉ một mask rỗng; báo số ca xác định thay vì điền 0.
Đợi Drive for desktop báo đồng bộ hoàn tất rồi kiểm tra file trên Drive web.
Việc copy sang ổ Drive không có nghĩa cloud upload đã hoàn thành ngay lập tức.

## 4. Giao thức padding

Giữ split segmentation tuần 3: **1534 train / 329 val / 329 test**, không đưa test vào
augmentation, loss, early stopping, chọn checkpoint hay chọn padding. Split đã xử lý
exact pixel duplicates; chưa chứng minh độc lập ở mức bệnh nhân hoặc ảnh gần trùng.

Train bằng GT box từ mask, jitter ngẫu nhiên ±10 px mỗi tọa độ hệ 1024. Loss
`0.5 Dice + 0.5 Focal`, checkpoint có loss validation GT-box nhỏ nhất. Focal γ=2,
α=0,25. Train không dùng ảnh classification-only làm mask rỗng giả.

Hộp tự sinh lấy trực tiếp từ box head của checkpoint ViT tuần 3. Không dùng CSV
localization cũ vì hộp trong CSV đã padding 8% và bị clip ở biên; không thể hoàn tác
chính xác. ViT không nhận mask hay GT box khi xuất hộp. Giữ ngưỡng phát hiện đã chọn
trên validation tuần 3; không chọn lại trên test segmentation tuần 4.

So sánh **cùng checkpoint MedSAM-LoRA** với padding 0% và 8%, không train hai mô hình
khác nhau rồi quy chênh lệch hoàn toàn cho padding. Theo quy ước hiện tại của repo:

```text
dx = 0.5 × padding × (xmax − xmin)
dy = 0.5 × padding × (ymax − ymin)
```

Hộp mở rộng được clip trong ảnh. 8% nghĩa là mỗi cạnh tăng 4% kích thước hộp gốc.
Chọn padding bằng **mean Dice automatic-prompt trên validation** của checkpoint tốt
nhất; bằng nhau chọn 0%. Không mặc định kết luận 8% tốt hơn trước khi có số liệu.
Test chỉ dùng để báo cáo sau khi đã ghi quyết định validation vào file.

Đánh giá thêm pretrained MedSAM làm baseline, cùng split/hộp/padding. Inference
theo thứ tự sigmoid low-resolution logits → nội suy xác suất về H×W ảnh crop →
ngưỡng mask 0,5. Báo Dice, IoU, HD95 theo ảnh và theo lớp; HD95 theo pixel của ảnh
crop vì dataset không cung cấp spacing để suy ra mm. Tập mask chỉ gồm ảnh có u,
không suy ra specificity trên ảnh không u từ tập này.

Không cache image embeddings khi train image-encoder LoRA, vì embeddings thay đổi
sau mỗi cập nhật. Trong một lượt inference được dùng chung embedding của một ảnh
cho các hộp/padding; không tái sử dụng embedding giữa baseline và model đã fine-tune.

## 5. Kiểm tra code và đưa vào Git

Trong thư mục source tuần 4, môi trường Python đã cài:

```bat
python -m unittest tests.test_huy_week4 -v
python -m unittest discover -s tests -v
```

Kiểm tra offline chỉ chứng minh code/protocol hoạt động trên dữ liệu tổng hợp và
SAM nhỏ, không thay thế việc train/evaluate trên MRI thật hoặc kiểm tra GPU 4 GB.

Sau khi đã xem kết quả thực tế, lưu báo cáo, JSON/CSV/hình vào
`reports/tuan4/medsam_lora_huy/results/`. Giữ checkpoint trên Drive, không đưa `.pth`
hoặc ảnh MRI lên Git. Notebook bàn giao phải chạy được; giữ source khớp checkpoint.

Tại repository Git trên Desktop, trước tiên xem `git status --short --branch`;
không ghi đè thay đổi chưa commit. Nếu trạng thái cho phép tạo nhánh mới:

```bat
cd /d "%USERPROFILE%\Desktop\BrainTumorDetect"
git fetch origin
git switch --no-track -c thai_van_huy_tuan4 origin/dev
```

Nếu nhánh đã tồn tại, dùng `git switch thai_van_huy_tuan4`, không chạy lại `-c`.
File `source/Huy_week4_changes.patch` đi cùng gói Drive chỉ thêm các file riêng ở mục 2.
Thay `DUONG_DAN_PATCH` bằng đường dẫn thật trong File Explorer:

```bat
git apply --check "DUONG_DAN_PATCH"
git apply --index "DUONG_DAN_PATCH"
git diff --cached --stat
```

Nếu dev đã đổi file liên quan, dừng để kiểm tra diff; không dùng force để che xung đột.
Thêm báo cáo/kết quả thực tế và chạy kiểm tra trước commit:

```bat
git add reports/tuan4/medsam_lora_huy
python -m unittest discover -s tests -v
git diff --cached --check
git commit -m "Add Huy Week 4 MedSAM-LoRA and box padding experiment"
git push -u origin thai_van_huy_tuan4
```

Tạo Pull Request: **base `dev` ← compare `thai_van_huy_tuan4`**. Mô tả cấu hình,
padding chọn từ validation, kết quả test thật, link checkpoint Drive và kiểm tra đã
chạy. Nếu chưa train xong thì chỉ tạo draft và ghi rõ trạng thái, không báo đã đạt mục tiêu.

## 6. Nguồn triển khai

- MedSAM: <https://github.com/bowang-lab/MedSAM> (`MedSAM_Inference.py`, `train_one_gpu.py`).
- Checkpoint chuẩn: <https://zenodo.org/records/10689643>, MD5 `3bb6db55bd0c9ca30b61248bca72f8d6`.
- SAM: <https://github.com/facebookresearch/segment-anything>.
- Dùng lại kiến trúc/loss đã có của nhóm trên dev; không gán kết quả từ bài báo cho lượt chạy này.

## 7. Bản sửa manifest JSON (27/11/2026)

Bản đầu bị lỗi `Prompt cache does not match the verified dataset or contains padded boxes`
trước khi train: khóa nhãn lớp trong `manifest['classes']` là số nguyên ở bộ nhớ,
nhưng thành chuỗi khi đọc lại từ JSON. Bản sửa tạo khóa chuỗi ngay từ đầu để
manifest, prompt cache và completion identity có cùng định dạng. Không bỏ kiểm tra
hash/split/padding, không sửa dữ liệu hay xuất lại hộp ViT.

Nếu đã giải nén source bản đầu, ZIP trong `Huy/tuan4/source` được cập nhật tại chỗ.
Chạy một ô trong notebook sau khi Drive đồng bộ bản sửa:

```python
with zipfile.ZipFile(DRIVE_WEEK4 / 'source/BrainTumorDetect_Huy_week4.zip') as z:
    assert b'Counter(str(' in z.read('BrainTumorDetect/data/medsam_huy_week4.py'), 'Cho Drive dong bo ban sua roi chay lai.'
    for name in ('data/medsam_huy_week4.py', 'tests/test_huy_week4.py', 'WEEK4_SOURCE.json'):
        (PROJECT_DIR / name).write_bytes(z.read('BrainTumorDetect/' + name))
```

Sau đó chạy lại Run all với `RUN_TRAIN=True`, `RUN_EVALUATE=True`, `RUN_PROBE=False`.
Bản sửa này áp dụng cho lượt chạy bị chặn trước epoch đầu tiên. Nếu đã có checkpoint
MedSAM-LoRA hoàn tất, giữ nguyên snapshot đi kèm checkpoint và kiểm tra identity
trước khi đổi code, không cập nhật source giữa lúc train.
