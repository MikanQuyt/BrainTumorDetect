"""Bộ Kiểm thử Chấp nhận Backend Tuần 7 (Huy / Bảo / Hải — theo Kế hoạch rút gọn Tuần 4–8).

Chức năng:
  1. Kiểm thử 40 ảnh MRI thực tế (10 ảnh/bộ × 4 bộ dữ liệu: DS1 Navoneel, DS2 indk214, DS3 BRISC 2025, DS4 BraTS 2020)
     thông qua `AutoInferenceService` (chế độ tự động Auto-Only) và `compute_tumor_area`:
       * Chống rò rỉ dữ liệu nghiêm ngặt:
         - DS1 (Huy): chọn từ fold 4 trong `reports/tuan5/huy_ds12/results/ds1_predictions.csv` (ưu tiên kèm gold mask `navoneel40`).
         - DS2 (Huy): chọn từ tập test Tuần 5 thực sự trong `reports/tuan5/huy_ds12/results/ds2_predictions.csv`.
         - DS3 (Hải): chọn từ `split == "test"` của `dataset/ds3_annotations.json` (tách cấp bệnh nhân 70/15/15).
         - DS4 (Bảo): chọn từ tập test Tuần 5 thực sự trong `reports/tuan5/bao/e2e_brats2020_per_sample.csv`
           (ánh xạ `BraTS20_Training_NNN` + `slice` sang `dataset/brats2020_png/images/volume_{int(NNN)}_slice_{Z}.png`
           và đối chiếu khớp 100% số pixel mask GT).
       * Xác nhận đầy đủ hợp đồng đầu ra 3 khung, tổng xác suất = 1.0, ngắt sớm (early_exit -> area_px == 0),
         hiệu chuẩn diện tích (`mm²` chỉ tính trên BraTS 1.0×1.0 mm², `None` trên DS1/DS2/DS3 chưa hiệu chuẩn),
         và tốc độ Warm Image Embedding Cache Hit (1 mẫu có u / bộ dữ liệu).
  2. Bộ kiểm thử ngoại lệ & tải nặng của Hải (Edge-Case & Stress Suite, 16 tình huống):
       * Ảnh không có u thực tế (DS2 & DS3), tệp không tồn tại, sai định dạng `.txt`, ảnh giả đuôi `.png`,
         tệp rỗng 0 byte, kích thước cực nhỏ `1×1` & `16×16`, kích thước cực lớn `4096×4096`, ảnh vượt ngưỡng
         an toàn `10000×10000`, kiểu `uint16` 12-bit, `float64` có `NaN/Inf` cục bộ, toàn bộ `NaN`, ảnh xám 2D,
         RGBA 4 kênh, 5 kênh sai chuẩn, đường dẫn Unicode tiếng Việt, và kiểm tra hiệu chuẩn `pixel_spacing_mm`.

Lưu ý:
  * Không sử dụng hay xây dựng giao diện Gradio/Streamlit (thuộc phạm vi của Nguyễn Phước Hoàng Quân).
  * Trọng số MedSAM-LoRA Tuần 4 của Bảo (BraTS 2020) hiện lưu trên Google Drive; nếu không truyền
    `--brats-medsam-lora-ckpt`, script tự động dùng `checkpoints/medsam_vit_b.pth` và ghi nhãn rõ
    `medsam_base_fallback` trong mọi báo cáo — không bao giờ bịa đặt số liệu.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any
import warnings

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
import torch

from app.inference_service import AutoInferenceService, InferenceResponse
from data.skull_crop import binarize_mask, read_image
from engine._common import save_json_atomic, validate_device
from utils.metrics import dice_score, iou_score

__all__ = [
    "select_ds1_test_samples",
    "select_ds2_test_samples",
    "select_ds3_test_samples",
    "select_ds4_test_samples",
    "verify_inference_contract",
    "run_edge_case_suite",
    "main",
]


def _pick_evenly(items: list[Any], k: int) -> list[Any]:
    if k <= 0 or not items:
        return []
    if len(items) <= k:
        return list(items)
    idxs = np.linspace(0, len(items) - 1, num=k, dtype=int)
    seen: set[int] = set()
    chosen: list[Any] = []
    for i in idxs.tolist():
        if i not in seen:
            seen.add(i)
            chosen.append(items[i])
    for i, item in enumerate(items):
        if len(chosen) >= k:
            break
        if i not in seen:
            seen.add(i)
            chosen.append(item)
    return chosen


def _write_csv_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ==============================================================================
# 1. Chọn mẫu kiểm thử thực tế không rò rỉ (Anti-Leakage Selection)
# ==============================================================================
def select_ds1_test_samples(root: Path, n: int = 10, fold: int = 4) -> list[dict[str, Any]]:
    """Chọn n ảnh held-out từ fold kiểm thử Tuần 5 của DS1 Navoneel (mặc định 6 u có gold mask + 4 không u)."""
    pred_csv = root / "reports/tuan5/huy_ds12/results/ds1_predictions.csv"
    gold_csv = root / "reports/tuan5/huy_ds12/results/ds1_gold40_predictions.csv"
    gold_mask_dir = root / "reports/tuan5/huy_ds12/navoneel40/masks"

    gold_map: dict[str, Path] = {}
    if gold_csv.exists() and gold_mask_dir.exists():
        with gold_csv.open(encoding="utf-8-sig") as fh:
            for idx, row in enumerate(csv.DictReader(fh), start=1):
                if int(row["fold"]) == fold:
                    sid = str(row["sample_id"]).replace("\\", "/")
                    cand = gold_mask_dir / f"{idx:02d}_{Path(sid).name}.png"
                    if cand.exists():
                        gold_map[sid] = cand

    tumor_gold: list[dict[str, Any]] = []
    tumor_other: list[dict[str, Any]] = []
    no_tumor: list[dict[str, Any]] = []

    with pred_csv.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if int(row["fold"]) != fold:
                continue
            sid = str(row["sample_id"]).replace("\\", "/")
            img_path = root / sid
            if not img_path.exists():
                continue
            has_t = int(row["true_tumor"]) == 1
            rec = {
                "dataset": "ds1_navoneel",
                "owner": "Huy",
                "sample_id": sid,
                "img_path": img_path,
                "mask_path": gold_map.get(sid),
                "true_tumor": has_t,
                "true_class": int(row["true_class"]),
                "true_label": "Tumor" if has_t else "No Tumor",
                "preprocess_mode": "raw",
                "pixel_spacing_mm": None,
                "split_source": f"reports/tuan5/huy_ds12/results/ds1_predictions.csv (fold={fold})",
            }
            if has_t:
                if sid in gold_map:
                    tumor_gold.append(rec)
                else:
                    tumor_other.append(rec)
            else:
                no_tumor.append(rec)

    n_tumor = min(len(tumor_gold) + len(tumor_other), max(1, int(round(n * 0.6))))
    n_notumor = min(len(no_tumor), n - n_tumor)
    chosen_tumor = _pick_evenly(tumor_gold, min(n_tumor, len(tumor_gold)))
    if len(chosen_tumor) < n_tumor:
        chosen_tumor.extend(_pick_evenly(tumor_other, n_tumor - len(chosen_tumor)))
    chosen_nt = _pick_evenly(no_tumor, n_notumor)
    return chosen_tumor + chosen_nt


def select_ds2_test_samples(root: Path, n: int = 10) -> list[dict[str, Any]]:
    """Chọn n ảnh held-out từ tập test Tuần 5 của DS2 indk214 (7 u phân tầng 3 lớp có mask + 3 không u)."""
    pred_csv = root / "reports/tuan5/huy_ds12/results/ds2_predictions.csv"
    label_map = {0: "No Tumor", 1: "Glioma", 2: "Meningioma", 3: "Pituitary"}

    by_class_seg: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: []}
    no_tumor: list[dict[str, Any]] = []

    with pred_csv.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            sid = str(row["sample_id"]).replace("\\", "/")
            img_path = root / sid
            if not img_path.exists():
                continue
            cls_id = int(row["true_class"])
            has_t = int(row["true_tumor"]) == 1
            if not has_t:
                no_tumor.append(
                    {
                        "dataset": "ds2_indk214",
                        "owner": "Huy",
                        "sample_id": sid,
                        "img_path": img_path,
                        "mask_path": None,
                        "true_tumor": False,
                        "true_class": 0,
                        "true_label": "No Tumor",
                        "preprocess_mode": "raw",
                        "pixel_spacing_mm": None,
                        "split_source": "reports/tuan5/huy_ds12/results/ds2_predictions.csv",
                    }
                )
            elif str(row.get("source", "")) == "segmentation" and cls_id in by_class_seg:
                mask_cand = img_path.with_name(f"{img_path.stem}_mask{img_path.suffix}")
                if mask_cand.exists():
                    by_class_seg[cls_id].append(
                        {
                            "dataset": "ds2_indk214",
                            "owner": "Huy",
                            "sample_id": sid,
                            "img_path": img_path,
                            "mask_path": mask_cand,
                            "true_tumor": True,
                            "true_class": cls_id,
                            "true_label": label_map.get(cls_id, str(cls_id)),
                            "preprocess_mode": "raw",
                            "pixel_spacing_mm": None,
                            "split_source": "reports/tuan5/huy_ds12/results/ds2_predictions.csv",
                        }
                    )

    n_notumor = min(len(no_tumor), max(1, n // 3))
    n_tumor = n - n_notumor
    quotas = {1: n_tumor // 3 + (1 if n_tumor % 3 >= 1 else 0), 2: n_tumor // 3 + (1 if n_tumor % 3 >= 2 else 0), 3: n_tumor // 3}
    chosen_tumor: list[dict[str, Any]] = []
    for cid in (1, 2, 3):
        chosen_tumor.extend(_pick_evenly(by_class_seg[cid], quotas[cid]))
    chosen_nt = _pick_evenly(no_tumor, n_notumor)
    return chosen_tumor + chosen_nt


def select_ds3_test_samples(root: Path, n: int = 10) -> list[dict[str, Any]]:
    """Chọn n ảnh held-out từ split=='test' của DS3 BRISC 2025 (7 u phân tầng 3 lớp có mask + 3 không u)."""
    ann_path = root / "dataset/ds3_annotations.json"
    recs = json.loads(ann_path.read_text(encoding="utf-8-sig"))
    label_map = {0: "No Tumor", 1: "Glioma", 2: "Meningioma", 3: "Pituitary"}

    by_class: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    for r in recs:
        if str(r.get("split", "")) != "test":
            continue
        rel = str(r["img_path"]).replace("\\", "/")
        ip = root / rel
        if not ip.exists():
            continue
        cls_id = int(r.get("sub_class_label", 0))
        has_t = int(r.get("has_tumor", 0)) == 1
        mp: Path | None = None
        if r.get("has_mask") and r.get("mask_path"):
            mc = root / str(r["mask_path"]).replace("\\", "/")
            if mc.exists():
                mp = mc
        if cls_id in by_class:
            by_class[cls_id].append(
                {
                    "dataset": "ds3_brisc2025",
                    "owner": "Hai",
                    "sample_id": rel,
                    "img_path": ip,
                    "mask_path": mp,
                    "true_tumor": has_t,
                    "true_class": cls_id,
                    "true_label": label_map.get(cls_id, str(cls_id)),
                    "preprocess_mode": "preprocessed",
                    "pixel_spacing_mm": None,
                    "split_source": "dataset/ds3_annotations.json (split=test)",
                }
            )

    n_notumor = min(len(by_class[0]), max(1, n // 3))
    n_tumor = n - n_notumor
    quotas = {1: n_tumor // 3 + (1 if n_tumor % 3 >= 1 else 0), 2: n_tumor // 3 + (1 if n_tumor % 3 >= 2 else 0), 3: n_tumor // 3}
    chosen: list[dict[str, Any]] = []
    for cid in (1, 2, 3):
        chosen.extend(_pick_evenly(by_class[cid], quotas[cid]))
    chosen.extend(_pick_evenly(by_class[0], n_notumor))
    return chosen


def select_ds4_test_samples(root: Path, n: int = 10) -> list[dict[str, Any]]:
    """Chọn n ảnh held-out từ tập test Tuần 5 của Bảo (BraTS 2020), đối chiếu khớp pixel mask GT."""
    pred_csv = root / "reports/tuan5/bao/e2e_brats2020_per_sample.csv"
    tumor_by_case: dict[str, list[dict[str, Any]]] = {}
    notumor_by_case: dict[str, list[dict[str, Any]]] = {}

    with pred_csv.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            cid = str(row["case_id"])
            m = re.match(r"BraTS20_Training_(\d+)$", cid)
            if not m:
                continue
            vol = int(m.group(1))
            sl = int(row["slice"])
            rel_img = f"dataset/brats2020_png/images/volume_{vol}_slice_{sl}.png"
            rel_msk = f"dataset/brats2020_png/masks/volume_{vol}_slice_{sl}.png"
            ip = root / rel_img
            mp = root / rel_msk
            if not (ip.exists() and mp.exists()):
                continue
            has_t = int(row["gt_tumor"]) == 1
            gt_px_csv = int(row["gt_mask_px"])
            item = {
                "dataset": "ds4_brats2020",
                "owner": "Bao",
                "sample_id": f"{cid}_z{sl:03d} ({rel_img})",
                "img_path": ip,
                "mask_path": mp,
                "true_tumor": has_t,
                "true_class": 1 if has_t else 0,
                "true_label": "Glioma" if has_t else "No Tumor",
                "gt_mask_px_csv": gt_px_csv,
                "preprocess_mode": "preprocessed",
                "pixel_spacing_mm": (1.0, 1.0),
                "split_source": "reports/tuan5/bao/e2e_brats2020_per_sample.csv (volume/slice verified)",
            }
            if has_t and gt_px_csv >= 250:
                tumor_by_case.setdefault(cid, []).append(item)
            elif not has_t and gt_px_csv == 0:
                notumor_by_case.setdefault(cid, []).append(item)

    # Chọn 1 lát cắt đại diện từ mỗi ca bệnh khác nhau để đa dạng tối đa, xác thực khớp pixel mask trên đĩa
    def _pick_verified_across_cases(bucket: dict[str, list[dict[str, Any]]], target: int) -> list[dict[str, Any]]:
        cases = sorted(bucket.keys())
        ordered_cases = _pick_evenly(cases, min(len(cases), target * 2))
        picked: list[dict[str, Any]] = []
        for cid in ordered_cases:
            if len(picked) >= target:
                break
            cands = bucket[cid]
            cand = cands[len(cands) // 2]
            raw_m = read_image(cand["mask_path"], cv2.IMREAD_GRAYSCALE)
            if raw_m is None:
                continue
            disk_px = int((binarize_mask(raw_m) > 0).sum())
            if disk_px == int(cand["gt_mask_px_csv"]):
                picked.append(cand)
        return picked

    n_notumor = max(1, n // 3)
    n_tumor = n - n_notumor
    return _pick_verified_across_cases(tumor_by_case, n_tumor) + _pick_verified_across_cases(notumor_by_case, n_notumor)


# ==============================================================================
# 2. Xác thực hợp đồng đầu ra 3 khung
# ==============================================================================
def verify_inference_contract(
    resp: InferenceResponse,
    *,
    expected_spacing_mm: tuple[float, float] | None,
) -> list[str]:
    """Kiểm tra toàn bộ ràng buộc hợp đồng backend Tuần 7; trả về danh sách lỗi (rỗng = PASS)."""
    errs: list[str] = []
    if not resp.ok or resp.result is None:
        return [f"Inference failed: {resp.error_code}: {resp.error_message}"]

    res = resp.result
    h, w = res.orig_shape
    if res.original_rgb.shape != (h, w, 3) or res.original_rgb.dtype != np.uint8:
        errs.append(f"original_rgb contract violated: shape={res.original_rgb.shape}, dtype={res.original_rgb.dtype}")
    if res.overlay_rgb.shape != (h, w, 3) or res.overlay_rgb.dtype != np.uint8:
        errs.append(f"overlay_rgb contract violated: shape={res.overlay_rgb.shape}, dtype={res.overlay_rgb.dtype}")
    if res.mask_orig.shape != (h, w) or res.mask_orig.dtype != np.bool_:
        errs.append(f"mask_orig contract violated: shape={res.mask_orig.shape}, dtype={res.mask_orig.dtype}")
    if not (0.0 <= res.tumor_prob <= 1.0):
        errs.append(f"tumor_prob out of [0,1]: {res.tumor_prob}")
    prob_sum = sum(res.class_prob_map().values())
    if abs(prob_sum - 1.0) > 1e-3:
        errs.append(f"class_probs sum != 1.0: {prob_sum}")
    if res.early_exit != (not res.has_tumor):
        errs.append(f"early_exit ({res.early_exit}) != not has_tumor ({not res.has_tumor})")
    if res.early_exit:
        if res.area.area_px != 0:
            errs.append(f"early_exit must yield area_px == 0, got {res.area.area_px}")
        if res.box_orig is not None:
            errs.append("early_exit must yield box_orig is None")
        if not np.array_equal(res.overlay_rgb, res.original_rgb):
            errs.append("early_exit overlay_rgb must equal original_rgb")
    else:
        if res.box_orig is None or len(res.box_orig) != 4:
            errs.append(f"tumor prediction missing valid box_orig: {res.box_orig}")

    if expected_spacing_mm is None:
        if res.area.is_calibrated or res.area.area_mm2 is not None:
            errs.append(f"uncalibrated image must return area_mm2=None, got {res.area.area_mm2}")
    else:
        expected_mm2 = float(res.area.area_px) * expected_spacing_mm[0] * expected_spacing_mm[1]
        if not res.area.is_calibrated or res.area.area_mm2 is None or abs(res.area.area_mm2 - expected_mm2) > 1e-4:
            errs.append(f"calibrated area_mm2 mismatch: got={res.area.area_mm2}, expected={expected_mm2}")

    if not res.disclaimer or "KHÔNG thay thế" not in res.disclaimer:
        errs.append("missing clinical decision-support disclaimer")

    return errs


# ==============================================================================
# 3. Bộ Kiểm thử Ngoại lệ & Tải nặng (Hải — Tuần 7)
# ==============================================================================
def run_edge_case_suite(
    service: AutoInferenceService,
    *,
    real_notumor_ds3: Path | None = None,
    real_notumor_ds2: Path | None = None,
) -> list[dict[str, Any]]:
    """Chạy 16 tình huống kiểm thử ngoại lệ và tải nặng của Hải trên dịch vụ thực tế."""
    results: list[dict[str, Any]] = []

    def _record(
        case_id: str,
        category: str,
        passed: bool,
        expected: str,
        actual: str,
        latency_ms: float,
        notes: str = "",
    ) -> None:
        results.append(
            {
                "case_id": case_id,
                "category": category,
                "passed": bool(passed),
                "expected": expected,
                "actual": actual,
                "latency_ms": round(float(latency_ms), 2),
                "notes": notes,
            }
        )

    with tempfile.TemporaryDirectory(prefix="btd_week7_edge_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # 1. Real no_tumor DS3
        if real_notumor_ds3 is not None and real_notumor_ds3.exists():
            t0 = time.perf_counter()
            r = service.safe_predict_file(real_notumor_ds3, preprocess_mode="preprocessed")
            dt = (time.perf_counter() - t0) * 1000.0
            ok = bool(r.ok and r.result is not None and r.result.early_exit and r.result.area.area_px == 0)
            actual = (
                f"ok={r.ok}, early_exit={r.result.early_exit}, p_tumor={r.result.tumor_prob:.4f}, area_px={r.result.area.area_px}"
                if r.result
                else f"err={r.error_code}"
            )
            _record("edge_01_real_notumor_ds3", "No Tumor", ok, "ok=True, early_exit=True, area_px=0", actual, dt, real_notumor_ds3.name)

        # 2. Real no_tumor DS2 (raw mode)
        if real_notumor_ds2 is not None and real_notumor_ds2.exists():
            t0 = time.perf_counter()
            r = service.safe_predict_file(real_notumor_ds2, preprocess_mode="raw")
            dt = (time.perf_counter() - t0) * 1000.0
            errs = verify_inference_contract(r, expected_spacing_mm=None)
            ok = bool(r.ok and r.result is not None and not errs and r.result.early_exit and r.result.area.area_px == 0)
            actual = (
                f"ok={r.ok}, early_exit={r.result.early_exit}, p_tumor={r.result.tumor_prob:.4f}, area_px={r.result.area.area_px}"
                if r.result
                else f"err={r.error_code}"
            )
            _record("edge_02_real_notumor_ds2_raw", "No Tumor", ok, "ok=True, early_exit=True, area_px=0", actual, dt, real_notumor_ds2.name)

        # 3. Missing file
        t0 = time.perf_counter()
        r = service.safe_predict_file(tmp_dir / "khong_ton_tai_mri.png")
        dt = (time.perf_counter() - t0) * 1000.0
        _record(
            "edge_03_missing_file",
            "Invalid File",
            (not r.ok) and r.error_code == "FILE_NOT_FOUND",
            "ok=False, error_code=FILE_NOT_FOUND",
            f"ok={r.ok}, error_code={r.error_code}",
            dt,
        )

        # 4. Wrong extension (.txt)
        txt_file = tmp_dir / "notes.txt"
        txt_file.write_text("not an mri image", encoding="utf-8")
        t0 = time.perf_counter()
        r = service.safe_predict_file(txt_file)
        dt = (time.perf_counter() - t0) * 1000.0
        _record(
            "edge_04_wrong_format_txt",
            "Invalid Format",
            (not r.ok) and r.error_code == "UNSUPPORTED_FORMAT",
            "ok=False, error_code=UNSUPPORTED_FORMAT",
            f"ok={r.ok}, error_code={r.error_code}",
            dt,
        )

        # 5. Fake .png (corrupt payload)
        fake_png = tmp_dir / "corrupt_fake.png"
        fake_png.write_bytes(b"THIS_IS_NOT_A_VALID_PNG_STREAM_1234567890")
        t0 = time.perf_counter()
        r = service.safe_predict_file(fake_png)
        dt = (time.perf_counter() - t0) * 1000.0
        _record(
            "edge_05_corrupt_fake_png",
            "Corrupt File",
            (not r.ok) and r.error_code == "CORRUPT_IMAGE",
            "ok=False, error_code=CORRUPT_IMAGE",
            f"ok={r.ok}, error_code={r.error_code}",
            dt,
        )

        # 6. Zero-byte PNG
        zero_png = tmp_dir / "empty_zero.png"
        zero_png.write_bytes(b"")
        t0 = time.perf_counter()
        r = service.safe_predict_file(zero_png)
        dt = (time.perf_counter() - t0) * 1000.0
        _record(
            "edge_06_zero_byte_png",
            "Corrupt File",
            (not r.ok) and r.error_code == "CORRUPT_IMAGE",
            "ok=False, error_code=CORRUPT_IMAGE",
            f"ok={r.ok}, error_code={r.error_code}",
            dt,
        )

        # 7. Tiny 1x1 image
        tiny1 = np.zeros((1, 1, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        r = service.safe_predict_image(tiny1, preprocess_mode="raw")
        dt = (time.perf_counter() - t0) * 1000.0
        errs = verify_inference_contract(r, expected_spacing_mm=None)
        ok = bool(r.ok and r.result is not None and not errs and r.result.orig_shape == (1, 1) and len(r.result.warnings) >= 1)
        _record(
            "edge_07_tiny_1x1",
            "Extreme Size",
            ok,
            "ok=True, shape=(1,1,3), tiny warning",
            f"ok={r.ok}, shape={r.result.original_rgb.shape if r.result else None}, warnings={len(r.result.warnings) if r.result else 0}",
            dt,
        )

        # 8. Tiny 16x16 image
        tiny16 = np.zeros((16, 16, 3), dtype=np.uint8)
        tiny16[4:12, 4:12] = 120
        t0 = time.perf_counter()
        r = service.safe_predict_image(tiny16, preprocess_mode="raw")
        dt = (time.perf_counter() - t0) * 1000.0
        errs = verify_inference_contract(r, expected_spacing_mm=None)
        ok = bool(r.ok and r.result is not None and not errs and r.result.orig_shape == (16, 16))
        _record(
            "edge_08_tiny_16x16",
            "Extreme Size",
            ok,
            "ok=True, shape=(16,16,3), contract PASS",
            f"ok={r.ok}, shape={r.result.original_rgb.shape if r.result else None}, errs={len(errs)}",
            dt,
        )

        # 9. Huge 4096x4096 image (MRI-like dark slice so memory & overlay path are verified cleanly)
        huge = np.zeros((4096, 4096, 3), dtype=np.uint8)
        cv2.circle(huge, (2048, 2048), 1200, (90, 90, 90), -1)
        t0 = time.perf_counter()
        r = service.safe_predict_image(huge, preprocess_mode="preprocessed")
        dt = (time.perf_counter() - t0) * 1000.0
        errs = verify_inference_contract(r, expected_spacing_mm=None)
        ok = bool(r.ok and r.result is not None and not errs and r.result.orig_shape == (4096, 4096))
        _record(
            "edge_09_huge_4096x4096",
            "Extreme Size",
            ok,
            "ok=True, shape=(4096,4096,3), no OOM",
            f"ok={r.ok}, shape={r.result.original_rgb.shape if r.result else None}, early_exit={r.result.early_exit if r.result else None}",
            dt,
        )
        del huge

        # 10. Oversized 10000x10000 decompression bomb (zero-RAM broadcast view)
        bomb = np.broadcast_to(np.uint8(0), (10000, 10000))
        t0 = time.perf_counter()
        r = service.safe_predict_image(bomb)
        dt = (time.perf_counter() - t0) * 1000.0
        _record(
            "edge_10_bomb_10000x10000",
            "Memory Guard",
            (not r.ok) and r.error_code == "IMAGE_TOO_LARGE",
            "ok=False, error_code=IMAGE_TOO_LARGE",
            f"ok={r.ok}, error_code={r.error_code}",
            dt,
        )

        # 11. uint16 12-bit medical grayscale
        u16 = np.zeros((256, 256), dtype=np.uint16)
        cv2.circle(u16, (128, 128), 80, 3200, -1)
        t0 = time.perf_counter()
        r = service.safe_predict_image(u16, preprocess_mode="preprocessed")
        dt = (time.perf_counter() - t0) * 1000.0
        errs = verify_inference_contract(r, expected_spacing_mm=None)
        ok = bool(r.ok and r.result is not None and not errs and r.result.original_rgb.dtype == np.uint8)
        _record(
            "edge_11_uint16_12bit",
            "Dtype & Depth",
            ok,
            "ok=True, converted safely to uint8 RGB",
            f"ok={r.ok}, dtype={r.result.original_rgb.dtype if r.result else None}, errs={len(errs)}",
            dt,
        )

        # 12. float64 with partial NaN and ±Inf (must emit zero RuntimeWarnings)
        f64 = np.zeros((128, 128, 3), dtype=np.float64)
        f64[20:100, 20:100, :] = 0.35
        f64[0, 0, 0] = np.nan
        f64[0, 1, 1] = np.inf
        f64[0, 2, 2] = -np.inf
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            r = service.safe_predict_image(f64, preprocess_mode="preprocessed")
        dt = (time.perf_counter() - t0) * 1000.0
        errs = verify_inference_contract(r, expected_spacing_mm=None)
        rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        ok = bool(r.ok and r.result is not None and not errs and len(rt_warns) == 0 and len(r.result.warnings) >= 1)
        _record(
            "edge_12_float64_partial_nan_inf",
            "Numeric Stability",
            ok,
            "ok=True, 0 RuntimeWarnings, sanitized warning logged",
            f"ok={r.ok}, rt_warnings={len(rt_warns)}, svc_warnings={len(r.result.warnings) if r.result else 0}",
            dt,
        )

        # 13. All-NaN float array rejected cleanly
        all_nan = np.full((64, 64, 3), np.nan, dtype=np.float32)
        t0 = time.perf_counter()
        r = service.safe_predict_image(all_nan)
        dt = (time.perf_counter() - t0) * 1000.0
        _record(
            "edge_13_all_nan_rejected",
            "Numeric Stability",
            (not r.ok) and r.error_code == "NON_FINITE_IMAGE",
            "ok=False, error_code=NON_FINITE_IMAGE",
            f"ok={r.ok}, error_code={r.error_code}",
            dt,
        )

        # 14. Grayscale 2D + RGBA 4ch PASS & 5ch REJECT
        rgba = np.zeros((128, 128, 4), dtype=np.uint8)
        rgba[:, :, 3] = 255
        ch5 = np.zeros((64, 64, 5), dtype=np.uint8)
        t0 = time.perf_counter()
        r_rgba = service.safe_predict_image(rgba, preprocess_mode="preprocessed")
        r_5ch = service.safe_predict_image(ch5)
        dt = (time.perf_counter() - t0) * 1000.0
        ok = bool(
            r_rgba.ok
            and r_rgba.result is not None
            and r_rgba.result.original_rgb.shape == (128, 128, 3)
            and (not r_5ch.ok)
            and r_5ch.error_code == "INVALID_CHANNELS"
        )
        _record(
            "edge_14_rgba_pass_5ch_reject",
            "Channel Handling",
            ok,
            "RGBA ok=True (H,W,3); 5ch INVALID_CHANNELS",
            f"rgba_ok={r_rgba.ok}, 5ch_err={r_5ch.error_code}",
            dt,
        )

        # 15. Non-ASCII Vietnamese path on Windows
        uni_path = tmp_dir / "ảnh_MRI_bệnh_nhân_thử_nghiệm.png"
        if real_notumor_ds3 is not None and real_notumor_ds3.exists():
            uni_path.write_bytes(real_notumor_ds3.read_bytes())
        else:
            ok_enc, enc = cv2.imencode(".png", np.zeros((128, 128, 3), dtype=np.uint8))
            assert ok_enc
            enc.tofile(str(uni_path))
        t0 = time.perf_counter()
        r = service.safe_predict_file(uni_path, preprocess_mode="preprocessed")
        dt = (time.perf_counter() - t0) * 1000.0
        errs = verify_inference_contract(r, expected_spacing_mm=None)
        _record(
            "edge_15_unicode_vietnamese_path",
            "Windows Unicode Path",
            bool(r.ok and r.result is not None and not errs),
            "ok=True on Unicode path",
            f"ok={r.ok}, errs={len(errs)}",
            dt,
            uni_path.name,
        )

        # 16. Invalid pixel_spacing_mm rejected cleanly
        valid_dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        r_neg = service.safe_predict_image(valid_dummy, pixel_spacing_mm=-0.5)
        r_nan = service.safe_predict_image(valid_dummy, pixel_spacing_mm=(float("nan"), 1.0))
        r_cal = service.safe_predict_image(valid_dummy, pixel_spacing_mm=(0.5, 1.0), preprocess_mode="preprocessed")
        dt = (time.perf_counter() - t0) * 1000.0
        ok = bool(
            (not r_neg.ok and r_neg.error_code == "INVALID_SPACING")
            and (not r_nan.ok and r_nan.error_code == "INVALID_SPACING")
            and (r_cal.ok and r_cal.result is not None and r_cal.result.area.is_calibrated)
        )
        _record(
            "edge_16_pixel_spacing_validation",
            "Tumor Area Calibration",
            ok,
            "negative/NaN -> INVALID_SPACING; (0.5,1.0) -> calibrated",
            f"neg={r_neg.error_code}, nan={r_nan.error_code}, cal_ok={r_cal.ok}",
            dt,
        )

    return results


# ==============================================================================
# 4. Chạy chấp nhận toàn diện 40 ảnh + 16 ngoại lệ & sinh báo cáo Tuần 7
# ==============================================================================
def _build_markdown_report(summary: dict[str, Any], ds_rows: list[dict[str, Any]], edge_rows: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        "# BÁO CÁO KIỂM THỬ CHẤP NHẬN BACKEND TUẦN 7 (CHẾ ĐỘ TỰ ĐỘNG)",
        "",
        f"- **Thời điểm chạy (UTC)**: `{summary['timestamp_utc']}`",
        f"- **Thiết bị thực thi**: `{summary['device']}` | **Offline HF Cache**: `{summary['local_files_only']}`",
        f"- **Phạm vi tuân thủ `kehoach_rutgon.pdf`**: Chế độ tự động (Auto-Only), đầu ra 3 khung (`original_rgb`, `overlay_rgb`, xác suất + diện tích `px`/`mm²`). **Loại trừ hoàn toàn** đường kính Feret, Tumor-to-Brain Ratio, chế độ tương tác/đo độ trễ click và phần giao diện Gradio/Streamlit + User Manual (thuộc phạm vi của Nguyễn Phước Hoàng Quân).",
        "",
        "## 1. Tổng quan Kết quả Chấp nhận 40 Ảnh Thực tế (10 ảnh/bộ × 4 bộ dữ liệu)",
        "",
        "| Bộ dữ liệu | Phụ trách | Trọng số MedSAM | Số ảnh | Hợp đồng PASS | Phát hiện đúng (U/Không u) | Mean Dice (mẫu có GT u) | Độ trễ trung bình (ms) | Cache Hit Speedup | Hiệu chuẩn mm² |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for ds_key, st in summary["datasets"].items():
        dice_str = f"{st['mean_dice_gt_tumor']:.4f} (n={st['n_gt_tumor_evaluated']})" if st["mean_dice_gt_tumor"] is not None else "N/A"
        spd_str = f"{st['cache_speedup']:.2f}× ({st['cache_cold_ms']:.0f}→{st['cache_warm_ms']:.0f} ms)" if st["cache_speedup"] is not None else "N/A"
        cal_str = "1.0×1.0 mm² (SRI24)" if st["calibrated_mm2"] else "Chưa hiệu chuẩn (`None`)"
        lines.append(
            f"| `{ds_key}` | {st['owner']} | `{st['medsam_weight_source']}` | {st['n_images']} | "
            f"{st['n_contract_pass']}/{st['n_images']} | {st['n_tumor_detection_correct']}/{st['n_images']} | "
            f"{dice_str} | {st['mean_latency_ms']:.1f} | {spd_str} | {cal_str} |"
        )

    ds4_src = summary["datasets"].get("ds4_brats2020", {}).get("medsam_weight_source", "")
    if ds4_src == "medsam_lora":
        ds4_note = (
            "> **Nguồn trọng số DS4 (BraTS 2020)**: Kiểm thử cục bộ đã nạp trực tiếp trọng số "
            "`checkpoints/tuan3/bao/loss_best.pth` (ViT-LoRA nhị phân 2 lớp) và "
            "`checkpoints/tuan4/bao/best_medsam_lora.pt` (`medsam_lora`), đạt phát hiện đúng "
            f"{summary['datasets']['ds4_brats2020']['n_tumor_detection_correct']}/"
            f"{summary['datasets']['ds4_brats2020']['n_images']} mẫu."
        )
    else:
        ds4_note = (
            "> **Lưu ý minh bạch về nguồn trọng số DS4 (BraTS 2020)**: Trọng số `best_medsam_lora.pt` "
            "chưa có trên đĩa cục bộ nên kiểm thử chạy dự phòng bằng `checkpoints/medsam_vit_b.pth` "
            f"(`{ds4_src}`)."
        )

    lines.extend(
        [
            "",
            ds4_note,
            ">",
            "> **Tuyên bố miễn trừ lâm sàng (Clinical Decision-Support Disclaimer)**: Hệ thống chỉ phục vụ mục đích nghiên cứu học thuật và hỗ trợ sàng lọc, khoanh vùng sơ bộ trên ảnh MRI 2D; KHÔNG thay thế chẩn đoán lâm sàng của bác sĩ chuyên khoa Chẩn đoán hình ảnh.",
            "",
            "## 2. Kết quả Kiểm thử Ngoại lệ & Tải nặng (Nguyễn Thành Hải — 16 Tình huống)",
            "",
            f"- **Tổng đạt**: **{summary['edge_cases']['n_pass']}/{summary['edge_cases']['n_total']}** (`100%` nếu toàn bộ đạt).",
            "",
            "| Mã kiểm thử | Nhóm | Trạng thái | Kỳ vọng | Kết quả thực tế | Thời gian (ms) |",
            "|---|---|---|---|---|---:|",
        ]
    )
    for er in edge_rows:
        st_badge = "PASS" if er["passed"] else "FAIL"
        lines.append(
            f"| `{er['case_id']}` | {er['category']} | **{st_badge}** | {er['expected']} | {er['actual']} | {er['latency_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Chi tiết 40 Mẫu MRI Thực tế (Chống rò rỉ Tập Test Tuần 5)",
            "",
            "| Bộ dữ liệu | Mẫu | Nhãn thật | Dự đoán | P(Tumor) | Ngắt sớm | Diện tích (px) | Diện tích (mm²) | Dice GT | Độ trễ (ms) | Hợp đồng |",
            "|---|---|---|---|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for r in ds_rows:
        mm2_str = f"{r['area_mm2']:.2f}" if r["area_mm2"] is not None else "None"
        dice_str = f"{r['dice_gt']:.4f}" if r["dice_gt"] is not None else "—"
        lines.append(
            f"| `{r['dataset']}` | `{Path(r['img_path']).name}` | {r['true_label']} | {r['pred_label']} | "
            f"{r['tumor_prob']:.4f} | {'Yes' if r['early_exit'] else 'No'} | {r['area_px']} | {mm2_str} | "
            f"{dice_str} | {r['latency_ms']:.1f} | {'PASS' if r['contract_pass'] else 'FAIL'} |"
        )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="Thư mục gốc dự án BrainTumorDetect")
    ap.add_argument("--out", default="reports/tuan7", help="Thư mục xuất báo cáo chấp nhận Tuần 7")
    ap.add_argument("--n-per-dataset", type=int, default=10, help="Số ảnh kiểm thử mỗi bộ dữ liệu (mặc định 10)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--local-files-only", action="store_true", help="Chỉ dùng cache HuggingFace cục bộ (offline)")
    ap.add_argument("--verify-md5", action="store_true", help="Kiểm tra MD5 của medsam_vit_b.pth trước khi chạy")
    ap.add_argument(
        "--brats-medsam-lora-ckpt",
        default=None,
        help="Đường dẫn tùy chọn tới checkpoint MedSAM-LoRA Tuần 4 của Bảo (nếu đã tải về máy)",
    )
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    device = validate_device(args.device)

    brats_lora: Path | None = None
    if args.brats_medsam_lora_ckpt:
        cand = Path(args.brats_medsam_lora_ckpt)
        if not cand.is_absolute():
            cand = root / cand
        if not cand.exists():
            raise FileNotFoundError(f"Không tìm thấy --brats-medsam-lora-ckpt: {cand}")
        brats_lora = cand

    dataset_jobs = [
        ("ds1_navoneel", "navoneel", "Huy", select_ds1_test_samples(root, n=args.n_per_dataset, fold=4), None),
        ("ds2_indk214", "indk214", "Huy", select_ds2_test_samples(root, n=args.n_per_dataset), None),
        ("ds3_brisc2025", "brisc2025", "Hai", select_ds3_test_samples(root, n=args.n_per_dataset), None),
        ("ds4_brats2020", "brats2020", "Bao", select_ds4_test_samples(root, n=args.n_per_dataset), brats_lora),
    ]

    all_rows: list[dict[str, Any]] = []
    ds_summaries: dict[str, Any] = {}
    brisc_service: AutoInferenceService | None = None
    real_notumor_ds2_path: Path | None = None
    real_notumor_ds3_path: Path | None = None

    t_suite_0 = time.perf_counter()
    for ds_key, preset_name, owner, samples, medsam_override in dataset_jobs:
        print(f"\n[Week 7 Acceptance] Loading preset='{preset_name}' for {ds_key} ({len(samples)} real slices)...", flush=True)
        t_load = time.perf_counter()
        svc = AutoInferenceService.from_preset(
            preset_name,
            root=root,
            medsam_lora_ckpt=medsam_override,
            device=device,
            verify_medsam_md5=bool(args.verify_md5),
            local_files_only=bool(args.local_files_only),
        )
        load_s = time.perf_counter() - t_load
        print(f"  Loaded in {load_s:.2f}s | medsam_weight_source={svc.medsam_weight_source}", flush=True)

        if preset_name == "brisc2025":
            brisc_service = svc

        ds_dices: list[float] = []
        ds_ious: list[float] = []
        ds_latencies: list[float] = []
        n_contract_pass = 0
        n_det_correct = 0
        cache_cold_ms: float | None = None
        cache_warm_ms: float | None = None
        cache_speedup: float | None = None
        cache_verified = False

        for idx, s in enumerate(samples, start=1):
            if ds_key == "ds2_indk214" and not s["true_tumor"] and real_notumor_ds2_path is None:
                real_notumor_ds2_path = s["img_path"]
            if ds_key == "ds3_brisc2025" and not s["true_tumor"] and real_notumor_ds3_path is None:
                real_notumor_ds3_path = s["img_path"]

            resp = svc.safe_predict_file(
                s["img_path"],
                pixel_spacing_mm=s["pixel_spacing_mm"],
                preprocess_mode=s["preprocess_mode"],
            )
            errs = verify_inference_contract(resp, expected_spacing_mm=s["pixel_spacing_mm"])
            contract_ok = len(errs) == 0
            if contract_ok:
                n_contract_pass += 1

            dice_val: float | None = None
            iou_val: float | None = None
            if resp.ok and resp.result is not None:
                res = resp.result
                ds_latencies.append(res.latency_ms)
                det_ok = bool(res.has_tumor == bool(s["true_tumor"]))
                if det_ok:
                    n_det_correct += 1

                if s["mask_path"] is not None and s["mask_path"].exists():
                    raw_gt = read_image(s["mask_path"], cv2.IMREAD_GRAYSCALE)
                    if raw_gt is not None:
                        gt_bool = binarize_mask(raw_gt) > 0
                        if gt_bool.shape == res.mask_orig.shape and (gt_bool.any() or s["true_tumor"]):
                            dice_val = float(dice_score(res.mask_orig, gt_bool))
                            iou_val = float(iou_score(res.mask_orig, gt_bool))
                            if s["true_tumor"] and gt_bool.any():
                                ds_dices.append(dice_val)
                                ds_ious.append(iou_val)

                # Kiểm tra Warm Embedding Cache Hit trên lát cắt có u đầu tiên đi vào Stage 2
                if (not cache_verified) and (not res.early_exit):
                    resp_warm = svc.safe_predict_file(
                        s["img_path"],
                        pixel_spacing_mm=s["pixel_spacing_mm"],
                        preprocess_mode=s["preprocess_mode"],
                    )
                    if resp_warm.ok and resp_warm.result is not None:
                        wr = resp_warm.result
                        cache_verified = bool(wr.cache_hit and wr.area.area_px == res.area.area_px)
                        cache_cold_ms = float(res.latency_ms)
                        cache_warm_ms = float(wr.latency_ms)
                        cache_speedup = float(cache_cold_ms / max(cache_warm_ms, 1e-6))

                row_dict = {
                    "dataset": ds_key,
                    "owner": owner,
                    "sample_index": idx,
                    "sample_id": s["sample_id"],
                    "img_path": s["img_path"].relative_to(root).as_posix() if s["img_path"].is_relative_to(root) else str(s["img_path"]),
                    "split_source": s["split_source"],
                    "preprocess_mode": s["preprocess_mode"],
                    "true_tumor": bool(s["true_tumor"]),
                    "true_label": s["true_label"],
                    "pred_tumor": bool(res.has_tumor),
                    "pred_label": res.pred_label,
                    "early_exit": bool(res.early_exit),
                    "tumor_prob": round(float(res.tumor_prob), 6),
                    "detection_correct": det_ok,
                    "area_px": int(res.area.area_px),
                    "area_mm2": round(float(res.area.area_mm2), 4) if res.area.area_mm2 is not None else None,
                    "is_calibrated": bool(res.area.is_calibrated),
                    "dice_gt": round(dice_val, 5) if dice_val is not None else None,
                    "iou_gt": round(iou_val, 5) if iou_val is not None else None,
                    "latency_ms": round(float(res.latency_ms), 2),
                    "medsam_weight_source": res.medsam_weight_source,
                    "contract_pass": contract_ok,
                    "contract_errors": "; ".join(errs),
                }
                print(
                    f"  [{idx:02d}/{len(samples)}] {Path(s['img_path']).name}: "
                    f"true={s['true_label']} -> pred={res.pred_label} (P={res.tumor_prob:.3f}, "
                    f"ee={res.early_exit}, px={res.area.area_px}, mm2={row_dict['area_mm2']}, "
                    f"dice={row_dict['dice_gt']}, {res.latency_ms:.0f}ms) [{'PASS' if contract_ok else 'FAIL'}]",
                    flush=True,
                )
            else:
                row_dict = {
                    "dataset": ds_key,
                    "owner": owner,
                    "sample_index": idx,
                    "sample_id": s["sample_id"],
                    "img_path": str(s["img_path"]),
                    "split_source": s["split_source"],
                    "preprocess_mode": s["preprocess_mode"],
                    "true_tumor": bool(s["true_tumor"]),
                    "true_label": s["true_label"],
                    "pred_tumor": False,
                    "pred_label": "ERROR",
                    "early_exit": False,
                    "tumor_prob": 0.0,
                    "detection_correct": False,
                    "area_px": 0,
                    "area_mm2": None,
                    "is_calibrated": False,
                    "dice_gt": None,
                    "iou_gt": None,
                    "latency_ms": 0.0,
                    "medsam_weight_source": svc.medsam_weight_source,
                    "contract_pass": False,
                    "contract_errors": "; ".join(errs),
                }
            all_rows.append(row_dict)

        ds_summaries[ds_key] = {
            "preset": preset_name,
            "owner": owner,
            "medsam_weight_source": svc.medsam_weight_source,
            "load_time_s": round(load_s, 3),
            "n_images": len(samples),
            "n_contract_pass": n_contract_pass,
            "n_tumor_detection_correct": n_det_correct,
            "n_gt_tumor_evaluated": len(ds_dices),
            "mean_dice_gt_tumor": round(float(np.mean(ds_dices)), 5) if ds_dices else None,
            "mean_iou_gt_tumor": round(float(np.mean(ds_ious)), 5) if ds_ious else None,
            "mean_latency_ms": round(float(np.mean(ds_latencies)), 2) if ds_latencies else 0.0,
            "calibrated_mm2": bool(samples and samples[0]["pixel_spacing_mm"] is not None),
            "cache_hit_verified": cache_verified,
            "cache_cold_ms": round(cache_cold_ms, 2) if cache_cold_ms is not None else None,
            "cache_warm_ms": round(cache_warm_ms, 2) if cache_warm_ms is not None else None,
            "cache_speedup": round(cache_speedup, 2) if cache_speedup is not None else None,
            "cache_stats": svc.cache_stats(),
        }
        if preset_name != "brisc2025":
            del svc

    # Chạy bộ kiểm thử ngoại lệ của Hải trên dịch vụ BRISC 2025 thực tế
    assert brisc_service is not None
    print("\n[Week 7 Acceptance] Running Hai's Edge-Case & Stress Suite (16 cases)...", flush=True)
    edge_rows = run_edge_case_suite(
        brisc_service,
        real_notumor_ds3=real_notumor_ds3_path,
        real_notumor_ds2=real_notumor_ds2_path,
    )
    for er in edge_rows:
        print(f"  [{'PASS' if er['passed'] else 'FAIL'}] {er['case_id']}: {er['actual']} ({er['latency_ms']:.1f}ms)", flush=True)

    total_wall_s = time.perf_counter() - t_suite_0
    n_edge_pass = sum(1 for r in edge_rows if r["passed"])
    n_real_pass = sum(1 for r in all_rows if r["contract_pass"])
    all_passed = (n_real_pass == len(all_rows)) and (n_edge_pass == len(edge_rows)) and (len(all_rows) == 4 * args.n_per_dataset)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": device,
        "local_files_only": bool(args.local_files_only),
        "n_per_dataset": int(args.n_per_dataset),
        "total_real_images": len(all_rows),
        "total_real_contract_pass": n_real_pass,
        "total_wall_seconds": round(total_wall_s, 2),
        "all_passed": all_passed,
        "datasets": ds_summaries,
        "edge_cases": {
            "n_total": len(edge_rows),
            "n_pass": n_edge_pass,
            "cases": edge_rows,
        },
        "real_samples": all_rows,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    save_json_atomic(out_dir / "week7_backend_acceptance.json", summary)
    _write_csv_atomic(out_dir / "week7_backend_acceptance.csv", all_rows)
    _write_csv_atomic(out_dir / "week7_edge_cases.csv", edge_rows)
    _write_text_atomic(out_dir / "BAO_CAO_TUAN7_BACKEND.md", _build_markdown_report(summary, all_rows, edge_rows))

    print(
        f"\n[Week 7 Acceptance] DONE in {total_wall_s:.1f}s | Real contract: {n_real_pass}/{len(all_rows)} "
        f"| Edge cases: {n_edge_pass}/{len(edge_rows)} | Saved to {out_dir}",
        flush=True,
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
