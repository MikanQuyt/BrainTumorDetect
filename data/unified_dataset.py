"""UnifiedBrainMRIDataset: đọc đồng nhất ảnh, nhãn phân loại và mặt nạ từ cả 4 bộ dữ liệu.

Mỗi record trong file JSON chú thích có dạng:
    {
      "dataset": "navoneel" | "indk214" | "brisc2025" | "brats2020",
      "img_path": "đường dẫn ảnh (tương đối so với root hoặc tuyệt đối)",
      "mask_path": "đường dẫn mask nhị phân" | null,
      "has_mask": true | false,            # True cho DS2, DS3, DS4; False cho DS1
      "has_tumor": 0 | 1,
      "sub_class_label": 0 No Tumor | 1 Glioma | 2 Meningioma | 3 Pituitary | -1 có u nhưng không rõ loại,
      "gt_box": [xmin, ymin, xmax, ymax] | null,   # pixel, ảnh gốc; nếu thiếu thì suy từ mask
      "split": "train" | "val" | "test" | "external_test",
      "fold": int | null                   # fold CV của DS1
    }
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from data.transforms import build_eval_transform, build_train_transform

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_IMAGENET_MEAN_ARR = np.array(IMAGENET_MEAN, dtype=np.float32)
_IMAGENET_STD_ARR = np.array(IMAGENET_STD, dtype=np.float32)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATION_FILES = (
    "dataset/ds1_annotations.json",
    "dataset/ds2_annotations.json",
    "dataset/ds3_annotations.json",
    "dataset/brats2020_annotations.json",
)


def _read(path, flag):
    # np.fromfile + imdecode để đọc được đường dẫn có ký tự Unicode trên Windows
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, flag) if buf.size else None


class UnifiedBrainMRIDataset(Dataset):
    """Trả về từ điển đồng nhất cho cả nhánh ViT (224) và nhánh MedSAM (1024).

    Args:
        annotation_files: một hoặc nhiều file JSON chú thích (mặc định nạp cả 4 bộ dữ liệu DS1, DS2, DS3, DS4).
        train: True dùng pipeline tăng cường; False dùng pipeline đánh giá. Bị ghi đè bởi `transform`.
        transform: Albumentations Compose tùy chỉnh (phải có bbox_params với label_fields=['class_labels']).
        datasets / split / fold / exclude_fold: lọc record theo bộ dữ liệu, tập chia, fold CV của DS1.
        root: thư mục gốc để nối với đường dẫn tương đối (mặc định: gốc dự án).
    """

    def __init__(self, annotation_files=None, train=True, transform=None, datasets=None,
                 split=None, fold=None, exclude_fold=None, root=None,
                 return_224: bool = True, return_1024: bool = True,
                 sam_norm_mode: str = "div255", mask_dtype: torch.dtype = torch.long):
        self.root = Path(root) if root else PROJECT_ROOT
        self.return_224 = bool(return_224)
        self.return_1024 = bool(return_1024)
        if sam_norm_mode not in ("div255", "minmax"):
            raise ValueError("sam_norm_mode phải là 'div255' hoặc 'minmax'")
        self.sam_norm_mode = sam_norm_mode
        self.mask_dtype = mask_dtype
        if annotation_files is None:
            annotation_files = [
                f for f in DEFAULT_ANNOTATION_FILES if (self.root / f).exists()
            ]
        elif isinstance(annotation_files, (str, Path)):
            annotation_files = [annotation_files]

        records = []
        for f in annotation_files:
            path = Path(f)
            path = path if path.is_absolute() else self.root / path
            with open(path, "r", encoding="utf-8-sig") as fh:
                loaded = json.load(fh)
            for r in loaded:
                # BraTS2020 là bộ dữ liệu Glioma: chuẩn hóa lát cắt có u (-1) về lớp 1 (glioma) cho huấn luyện 4 lớp
                if r.get("dataset") == "brats2020" and int(r.get("has_tumor", 0)) == 1 and int(r.get("sub_class_label", -1)) == -1:
                    r = dict(r, sub_class_label=1)
                records.append(r)

        if isinstance(datasets, str):
            ds_set = set() if datasets == "all" else {datasets}
        else:
            ds_list = list(datasets or [])
            ds_set = set() if "all" in ds_list else set(ds_list)

        self.records = [
            r for r in records
            if (not ds_set or r["dataset"] in ds_set)
            and (split is None or r.get("split") == split)
            and (fold is None or r.get("fold") == fold)
            and (exclude_fold is None or r.get("fold") != exclude_fold)
        ]
        self.transform = transform or (build_train_transform() if train else build_eval_transform())

    def __len__(self):
        return len(self.records)

    def filter_records(self, predicate: Callable[[dict], bool]) -> int:
        """Lọc tại chỗ danh sách bản ghi theo điều kiện `predicate(rec)` và trả về số lượng còn lại."""
        self.records = [r for r in self.records if predicate(r)]
        return len(self.records)

    def subsample(self, limit: int | None, seed: int = 42) -> int:
        """Lấy mẫu cố định theo `seed` giữ nguyên thứ tự gốc và trả về số lượng còn lại."""
        if limit and len(self.records) > int(limit):
            rng = np.random.RandomState(int(seed))
            keep = sorted(rng.choice(len(self.records), int(limit), replace=False))
            self.records = [self.records[i] for i in keep]
        return len(self.records)

    def replace_records(self, records: Sequence[dict]) -> int:
        """Thay thế danh sách bản ghi (dùng cho chia fold CV hoặc lọc rò rỉ liên miền)."""
        self.records = list(records)
        return len(self.records)

    def get_record(self, index: int) -> dict:
        """Trả về metadata bản ghi tại vị trí `index`."""
        return self.records[index]

    def iter_records(self) -> tuple[dict, ...]:
        """Trả về bản chụp bất biến (tuple) các bản ghi để duyệt metadata an toàn."""
        return tuple(self.records)

    def _path(self, p):
        p = Path(p)
        return p if p.is_absolute() else self.root / p

    def __getitem__(self, idx):
        rec = self.records[idx]

        image = _read(self._path(rec["img_path"]), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {rec['img_path']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]

        has_mask = bool(rec.get("has_mask")) and bool(rec.get("mask_path"))
        mask_resized = False
        if has_mask:
            mask = _read(self._path(rec["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(f"Không đọc được mask: {rec['mask_path']}")
            if mask.shape != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                mask_resized = True
            thr = 127 if int(mask.max()) > 1 else 0
            mask = (mask > thr).astype(np.uint8)
        else:
            mask = np.zeros((h, w), dtype=np.uint8)

        has_tumor = int(rec["has_tumor"])
        sub_label = int(rec["sub_class_label"])

        box = None if mask_resized else rec.get("gt_box")
        if box is None and has_mask and mask.any():
            ys, xs = np.where(mask > 0)
            box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        bboxes = []
        if has_tumor and box is not None:
            x0, y0, x1, y1 = (float(v) for v in box)
            x0, x1 = np.clip([x0, x1], 0, w)
            y0, y1 = np.clip([y0, y1], 0, h)
            if x1 > x0 and y1 > y0:  # box suy biến làm Albumentations báo lỗi
                bboxes = [[float(x0), float(y0), float(x1), float(y1)]]

        orig_image, orig_mask = image, mask
        out = self.transform(image=image, mask=mask, bboxes=bboxes, class_labels=[sub_label] * len(bboxes))
        image, mask = out["image"], out["mask"]

        # Nếu phép xoay/cắt làm biến mất hoàn toàn mask khối u -> lùi về ảnh gốc để tránh nhãn dương giả
        if has_mask and has_tumor and orig_mask.any() and not mask.any():
            image, mask = orig_image, orig_mask

        h, w = image.shape[:2]

        # Nếu có mask sau augmentation -> tính lại hộp bao sát trực tiếp từ mask (tránh phình hộp +50% khi xoay)
        if has_mask and has_tumor and mask.any():
            ys, xs = np.where(mask > 0)
            box_px = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)
            has_box = True
        else:
            has_box = len(out["bboxes"]) > 0
            box_px = np.array(out["bboxes"][0][:4], dtype=np.float32) if has_box else np.zeros(4, np.float32)
        box_norm = box_px / np.array([w, h, w, h], dtype=np.float32)

        sample = {
            "binary_label": torch.tensor(has_tumor, dtype=torch.long),
            "sub_class_label": torch.tensor(sub_label, dtype=torch.long),
            "gt_box": torch.from_numpy(box_norm * 1024.0),   # pixel hệ 1024 (prompt MedSAM)
            "gt_box_norm": torch.from_numpy(box_norm),       # [0, 1] (nhánh hồi quy box của ViT)
            "has_box": torch.tensor(has_box, dtype=torch.bool),
            "has_mask": torch.tensor(has_mask, dtype=torch.bool),
            "dataset": rec["dataset"],
        }
        if self.return_224:
            img224 = cv2.resize(image, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            img224 = (img224 - _IMAGENET_MEAN_ARR) / _IMAGENET_STD_ARR
            sample["image_224"] = torch.from_numpy(img224).permute(2, 0, 1).contiguous()
        if self.return_1024:
            if self.sam_norm_mode == "minmax":
                img1024 = cv2.resize(image, (1024, 1024), interpolation=cv2.INTER_CUBIC).astype(np.float32)
                mn, mx = float(img1024.min()), float(img1024.max())
                img1024 = (img1024 - mn) / max(mx - mn, 1e-8)
            else:
                img1024 = cv2.resize(image, (1024, 1024), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            mask1024 = cv2.resize(mask, (1024, 1024), interpolation=cv2.INTER_NEAREST)
            sample["image_1024"] = torch.from_numpy(img1024).permute(2, 0, 1).contiguous()
            sample["gt_mask"] = torch.from_numpy(mask1024).to(dtype=self.mask_dtype)
        return sample

