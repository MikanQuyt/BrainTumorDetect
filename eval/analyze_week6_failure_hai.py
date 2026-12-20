"""Phân tích Failure Cases Tuần 6 trên cả 4 bộ dữ liệu MRI (DS1–DS4) — Nguyễn Thanh Hải.

Ba nhóm ca lỗi trọng tâm:
  1. U siêu nhỏ (`TINY_TUMOR`): diện tích khối u < 1.5% vùng não, dễ bị mất tín hiệu khi qua các tầng
     pooling/patchification 16x16 của ViT và sụp đổ Dice khi lệch hộp nhẹ.
  2. U sát não thất / vùng đường giữa (`PERIVENTRICULAR_MIDLINE` & `FP_SYMMETRY`): khối u nằm sát vùng
     não thất bên / đường giữa (`|cx - 0.5| <= 0.16`, `0.25 <= cy <= 0.68` trên lát cắt axial/coronal)
     hoặc ảnh lành `no_tumor` có cấu trúc đối xứng sáng gây báo giả (FP) và lệch hộp.
  3. Ảnh nhiễu chuyển động / mờ ranh giới (`MOTION_BLUR_OR_BOUNDARY`): ảnh có độ sắc nét biên thấp,
     bóng ma chuyển động (ghosting) hoặc khối u thâm nhiễm mờ biên làm HD95 tăng vọt / Dice sụt dù
     hộp phát hiện tương đối đúng.

Đồng thời cài đặt thực nghiệm Prototype & Lộ trình phát triển **Bilateral Symmetry Filtering**
(`utils/symmetry_filter.py`) để lọc điểm nóng đối xứng giả vùng não thất/mạch máu sọ.

Chế độ chạy:
  - Offline (mặc định, chạy ngay trên máy cá nhân): phân tích toàn bộ CSV per-sample Tuần 5 + annotations
    của cả 4 bộ dữ liệu (`DS1–DS4`) + 40 mask `navoneel40`, xuất CSV/JSON, biểu đồ định lượng & demo
    Bilateral Symmetry Filtering, và báo cáo `reports/tuan6/hai/BAO_CAO_TUAN6_HAI.md`.
  - Online (`--with-images`, chạy nhẹ ~5–10 phút trên Google Colab khi có ảnh MRI gốc): đo trực tiếp
    chỉ số nhiễu chuyển động (Laplacian, Tenengrad, Ghosting Ratio) và chạy Bilateral Symmetry Filtering
    trên ảnh MRI thật của các ca lỗi ở cả 4 bộ dữ liệu + xuất lưới ảnh trực quan (`fig4`, `fig5`).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from utils.symmetry_filter import (
    SymmetryFilterConfig,
    apply_bilateral_symmetry_filter,
    compute_mri_quality_metrics,
)

DATASET_ORDER = ("DS1_Navoneel", "DS2_indk214", "DS3_BRISC2025", "DS4_BraTS2020")
DATASET_LABELS = {
    "DS1_Navoneel": "DS1\nNavoneel",
    "DS2_indk214": "DS2\nindk214",
    "DS3_BRISC2025": "DS3\nBRISC 2025",
    "DS4_BraTS2020": "DS4\nBraTS2020",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _read_json(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "y")


def _read_gray_pil(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("L"))


def _f(val: Any, default: float = float("nan")) -> float:
    if val is None or val == "" or str(val).strip().lower() in ("nan", "none"):
        return default
    return float(val)


def _norm_box_in_crop(
    box_xyxy: Sequence[float] | None,
    crop_w: float,
    crop_h: float,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> tuple[float, float, float, float]:
    """Chuẩn hóa tọa độ tâm `(cx, cy)`, khoảng cách trục giữa `|cx - 0.5|`, và diện tích hộp (%) trong vùng não."""
    if not box_xyxy or len(box_xyxy) != 4 or crop_w <= 0 or crop_h <= 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    cx = (0.5 * (x1 + x2) - offset_x) / crop_w
    cy = (0.5 * (y1 + y2) - offset_y) / crop_h
    bw = max(0.0, x2 - x1) / crop_w
    bh = max(0.0, y2 - y1) / crop_h
    return float(np.clip(cx, 0.0, 1.0)), float(np.clip(cy, 0.0, 1.0)), abs(cx - 0.5), float(bw * bh * 100.0)


def _resolve_ds1_gold40_mask_map(repo: Path) -> dict[str, Path]:
    mask_dir = repo / "reports/tuan5/huy_ds12/navoneel40/masks"
    if not mask_dir.is_dir():
        return {}
    out: dict[str, Path] = {}
    for p in sorted(mask_dir.glob("*.png")):
        # Định dạng: <idx>_<orig_filename>.png
        parts = p.name.split("_", 1)
        if len(parts) == 2 and parts[1].endswith(".png"):
            out[parts[1][:-4]] = p
    return out


def _ds2_ann_key(sample_id: str) -> str:
    p = Path(sample_id)
    if "Segmentation" in p.parts:
        return f"{p.parent.name.lower().replace(' ', '_')}_{p.stem}"
    return f"{p.parent.parent.name.lower()}_{p.parent.name.lower()}_{p.stem}"


def load_unified_samples(repo_root: Path) -> list[dict[str, Any]]:
    """Tổng hợp toàn bộ bản ghi kiểm thử Tuần 5 + metadata `annotations.json` trên cả 4 bộ dữ liệu."""
    records: list[dict[str, Any]] = []

    # --- 1. DS1: Navoneel (253 mẫu phân loại + 40 mask Navoneel-40) ---
    ds1_ann = {
        (Path(r["img_path"]).parent.name, Path(r["img_path"]).stem): r
        for r in _read_json(repo_root / "dataset/ds1_annotations.json")
    }
    ds1_cls = _read_csv(repo_root / "reports/tuan5/huy_ds12/results/ds1_predictions.csv")
    g40_map = {r["sample_id"]: r for r in _read_csv(repo_root / "reports/tuan5/huy_ds12/results/ds1_gold40_predictions.csv")}
    g40_masks = _resolve_ds1_gold40_mask_map(repo_root)

    for r in ds1_cls:
        sid = r["sample_id"]
        p = Path(sid)
        ann = ds1_ann.get((p.parent.name, p.stem), {})
        has_tum = int(r["true_tumor"])
        pred_tum = int(r["pred_tumor"])
        g40 = g40_map.get(sid)
        cx, cy, dmid, area_pct = float("nan"), float("nan"), float("nan"), float("nan")
        mask_path = ""
        if g40:
            mp = g40_masks.get(p.name)
            if mp and mp.is_file():
                mask_path = str(mp.relative_to(repo_root)).replace("\\", "/")
                m_arr = _read_gray_pil(mp) > 127
                ys, xs = np.where(m_arr)
                if xs.size > 0:
                    cb = ann.get("crop_box") or [0, 0, m_arr.shape[1], m_arr.shape[0]]
                    bw = max(float(cb[2] - cb[0]), 1.0)
                    bh = max(float(cb[3] - cb[1]), 1.0)
                    cx = float((xs.mean() - cb[0]) / bw)
                    cy = float((ys.mean() - cb[1]) / bh)
                    dmid = abs(cx - 0.5)
                    area_pct = float(100.0 * m_arr.sum() / (bw * bh))

        raw_d = _f(g40["dice_raw"]) if g40 else float("nan")
        post_d = _f(g40["dice_final"]) if g40 else float("nan")
        records.append({
            "dataset": "DS1_Navoneel",
            "sample_id": sid,
            "img_path": ann.get("img_path", ""),
            "mask_path": mask_path,
            "has_tumor": has_tum,
            "pred_tumor": pred_tum,
            "sub_class": "tumor" if has_tum == 1 else "no_tumor",
            "plane_code": "unknown",
            "has_seg_eval": g40 is not None,
            "early_exit": bool(has_tum == 1 and pred_tum == 0) if g40 is None else bool(int(g40["early_exit"]) == 1),
            "tumor_prob": _f(r["p_tumor"]),
            "box_iou": float("nan"),
            "raw_dice": raw_d,
            "mask_dice": post_d,
            "delta_dice_post": (post_d - raw_d) if (not np.isnan(raw_d) and not np.isnan(post_d)) else float("nan"),
            "hd95_px": float("nan"),
            "brain_area_pct": area_pct,
            "cx_norm": cx,
            "cy_norm": cy,
            "midline_dist": dmid,
        })

    # --- 2. DS2: indk214 (1.361 mẫu test: 1.032 cls + 329 seg) ---
    ds2_ann = {Path(r["img_path"]).stem: r for r in _read_json(repo_root / "dataset/ds2_annotations.json")}
    ds2_cls_names = {"0": "no_tumor", "1": "glioma", "2": "meningioma", "3": "pituitary"}
    for r in _read_csv(repo_root / "reports/tuan5/huy_ds12/results/ds2_predictions.csv"):
        sid = r["sample_id"]
        ann = ds2_ann.get(_ds2_ann_key(sid), {})
        has_tum = int(r["true_tumor"])
        pred_tum = int(r["pred_tumor"])
        is_seg = r["source"] == "segmentation"
        cx = cy = dmid = area_pct = float("nan")
        if is_seg and ann.get("gt_box") and ann.get("crop_box"):
            cb = ann["crop_box"]
            bw = max(float(cb[2] - cb[0]), 1.0)
            bh = max(float(cb[3] - cb[1]), 1.0)
            cx, cy, dmid, _ = _norm_box_in_crop(ann["gt_box"], bw, bh)
            gt_px = _f(r.get("gt_pixels"))
            if not np.isnan(gt_px):
                area_pct = float(100.0 * gt_px / (bw * bh))

        raw_d = _f(r.get("dice_raw")) if is_seg else float("nan")
        post_d = _f(r.get("dice_final")) if is_seg else float("nan")
        records.append({
            "dataset": "DS2_indk214",
            "sample_id": sid,
            "img_path": ann.get("img_path", ""),
            "mask_path": ann.get("mask_path", ""),
            "has_tumor": has_tum,
            "pred_tumor": pred_tum,
            "sub_class": ds2_cls_names.get(str(r["true_class"]), str(r["true_class"])),
            "plane_code": "unknown",
            "has_seg_eval": is_seg,
            "early_exit": bool(int(r["early_exit"]) == 1),
            "tumor_prob": _f(r["p_tumor"]),
            "box_iou": _f(r.get("box_iou")) if is_seg else float("nan"),
            "raw_dice": raw_d,
            "mask_dice": post_d,
            "delta_dice_post": (post_d - raw_d) if (not np.isnan(raw_d) and not np.isnan(post_d)) else float("nan"),
            "hd95_px": float("nan"),
            "brain_area_pct": area_pct,
            "cx_norm": cx,
            "cy_norm": cy,
            "midline_dist": dmid,
        })

    # --- 3. DS3: BRISC 2025 (900 test: 181 no_tumor từ hybrid + 719 có u từ box mode tối ưu) ---
    ds3_ann = {Path(r["img_path"]).name: r for r in _read_json(repo_root / "dataset/ds3_annotations.json")}
    ds3_rows = _read_csv(repo_root / "reports/tuan5/hai/e2e_brisc2025_per_sample.csv")
    ds3_use = [
        r for r in ds3_rows
        if (r["prompt_mode"] == "hybrid" and int(r["has_tumor_gt"]) == 0)
        or (r["prompt_mode"] == "box" and int(r["has_tumor_gt"]) == 1)
    ]
    for r in ds3_use:
        fname = r["file"]
        ann = ds3_ann.get(fname, {})
        has_tum = int(r["has_tumor_gt"])
        ee = _parse_bool(r["early_exit"])
        pred_tum = 0 if ee else 1
        cx = cy = dmid = area_pct = float("nan")
        if has_tum == 1 and ann.get("gt_box"):
            sb = ann.get("skull_box") or [0, 0, ann.get("img_w", 512), ann.get("img_h", 512)]
            bw = max(float(sb[2] - sb[0]), 1.0)
            bh = max(float(sb[3] - sb[1]), 1.0)
            cx, cy, dmid, area_pct = _norm_box_in_crop(ann["gt_box"], bw, bh, float(sb[0]), float(sb[1]))

        raw_d = _f(r.get("raw_dice")) if has_tum == 1 else float("nan")
        post_d = _f(r.get("post_dice")) if has_tum == 1 else float("nan")
        records.append({
            "dataset": "DS3_BRISC2025",
            "sample_id": fname,
            "img_path": ann.get("img_path", ""),
            "mask_path": ann.get("mask_path", ""),
            "has_tumor": has_tum,
            "pred_tumor": pred_tum,
            "sub_class": r["true_class"],
            "plane_code": ann.get("plane_code", "unknown"),
            "has_seg_eval": has_tum == 1,
            "early_exit": ee,
            "tumor_prob": _f(r["tumor_prob"]),
            "box_iou": _f(r.get("box_iou")) if has_tum == 1 else float("nan"),
            "raw_dice": raw_d,
            "mask_dice": post_d,
            "delta_dice_post": (post_d - raw_d) if (not np.isnan(raw_d) and not np.isnan(post_d)) else float("nan"),
            "hd95_px": _f(r.get("post_hd95")) if has_tum == 1 else float("nan"),
            "brain_area_pct": area_pct,
            "cx_norm": cx,
            "cy_norm": cy,
            "midline_dist": dmid,
        })

    # --- 4. DS4: BraTS2020 (6.175 lát test: 3.373 có u + 2.802 không u) ---
    ds4_ann = {(int(r["volume"]), int(r["slice"])): r for r in _read_json(repo_root / "dataset/brats2020_annotations.json")}
    for r in _read_csv(repo_root / "reports/tuan5/bao/e2e_brats2020_per_sample.csv"):
        vol_id = int(r["case_id"].split("_")[-1])
        sl_idx = int(r["slice"])
        ann = ds4_ann.get((vol_id, sl_idx), {})
        has_tum = int(r["gt_tumor"])
        pred_tum = int(r["pred_tumor"])
        cx = cy = dmid = area_pct = float("nan")
        if has_tum == 1:
            gt_px = _f(r.get("gt_mask_px"), 0.0)
            area_pct = float(100.0 * gt_px / (240.0 * 240.0))
            if ann.get("gt_box"):
                cx, cy, dmid, _ = _norm_box_in_crop(ann["gt_box"], 240.0, 240.0)

        raw_d = _f(r.get("raw_dice")) if has_tum == 1 else float("nan")
        post_d = _f(r.get("post_dice")) if has_tum == 1 else float("nan")
        records.append({
            "dataset": "DS4_BraTS2020",
            "sample_id": f"{r['case_id']}_z{sl_idx:03d}",
            "img_path": r.get("rel_img_path") or ann.get("img_path", ""),
            "mask_path": ann.get("mask_path", ""),
            "has_tumor": has_tum,
            "pred_tumor": pred_tum,
            "sub_class": "whole_tumor" if has_tum == 1 else "no_tumor",
            "plane_code": "ax",
            "has_seg_eval": has_tum == 1,
            "early_exit": bool(int(r["early_exit"]) == 1),
            "tumor_prob": _f(r["tumor_prob"]),
            "box_iou": _f(r.get("box_iou")) if has_tum == 1 else float("nan"),
            "raw_dice": raw_d,
            "mask_dice": post_d,
            "delta_dice_post": (post_d - raw_d) if (not np.isnan(raw_d) and not np.isnan(post_d)) else float("nan"),
            "hd95_px": _f(r.get("post_hd95_1024")) if has_tum == 1 else float("nan"),
            "brain_area_pct": area_pct,
            "cx_norm": cx,
            "cy_norm": cy,
            "midline_dist": dmid,
        })

    return records


def classify_failure_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Gắn nhãn các nguyên nhân lỗi (có thể giao nhau) cho một bản ghi kiểm thử."""
    has_tum = rec["has_tumor"]
    pred_tum = rec["pred_tumor"]
    is_seg = rec["has_seg_eval"]
    dice = rec["mask_dice"]
    hd95 = rec["hd95_px"]
    biou = rec["box_iou"]
    ap = rec["brain_area_pct"]
    dmid = rec["midline_dist"]
    cy = rec["cy_norm"]

    is_fn = has_tum == 1 and pred_tum == 0
    is_fp = has_tum == 0 and pred_tum == 1
    is_low_dice = is_seg and (not np.isnan(dice)) and dice < 0.65
    is_high_hd95 = is_seg and (not np.isnan(hd95)) and hd95 > 40.0
    is_fail = is_fn or is_fp or is_low_dice or is_high_hd95

    is_tiny = bool(has_tum == 1 and (not np.isnan(ap)) and ap < 1.5)
    # Vùng sát não thất / đường giữa trên mặt cắt axial/coronal (loại trừ sagittal vì trục ngang là trước-sau)
    is_midline_zone = bool(
        has_tum == 1
        and rec["plane_code"] != "sa"
        and (not np.isnan(dmid))
        and (not np.isnan(cy))
        and dmid <= 0.16
        and 0.25 <= cy <= 0.68
    )
    # Sai lệch biên nặng / nghi ngờ nhiễu chuyển động trên khối u không quá nhỏ (hoặc HD95/box-mask phân kỳ)
    is_boundary_blur_proxy = bool(
        is_fail
        and has_tum == 1
        and not is_tiny
        and (
            (not np.isnan(hd95) and hd95 > 40.0)
            or ((not np.isnan(biou)) and biou >= 0.45 and is_low_dice)
            or (is_low_dice and (np.isnan(ap) or ap >= 1.5))
        )
    )

    # Nhãn nguyên nhân chính ưu tiên để lập chỉ mục đại diện
    if is_fp:
        primary = "FP_MIDLINE_SYMMETRY"
    elif is_fail and is_tiny:
        primary = "TINY_TUMOR"
    elif is_fail and is_midline_zone and (rec["sub_class"] != "pituitary" or is_fn or is_high_hd95):
        primary = "PERIVENTRICULAR_MIDLINE"
    elif is_boundary_blur_proxy:
        primary = "MOTION_BLUR_OR_BOUNDARY"
    elif is_fn:
        primary = "FN_MISSED_TUMOR"
    elif is_fail:
        primary = "LOCALIZATION_DRIFT"
    else:
        primary = "OK"

    return {
        **rec,
        "is_failure": is_fail,
        "is_fn": is_fn,
        "is_fp": is_fp,
        "is_low_dice": is_low_dice,
        "is_high_hd95": is_high_hd95,
        "is_tiny": is_tiny,
        "is_periventricular_midline": is_midline_zone or is_fp,
        "is_boundary_blur_proxy": is_boundary_blur_proxy,
        "primary_category": primary,
    }


def compute_tables(enriched: list[dict[str, Any]], repo_root: Path) -> dict[str, Any]:
    """Tính 4 bảng tổng hợp định lượng Tuần 6 và danh sách ca đại diện."""
    # 1. Bảng phân bố Failure Cases trên 4 bộ dữ liệu
    tax_rows: list[dict[str, Any]] = []
    for ds in DATASET_ORDER:
        sub = [r for r in enriched if r["dataset"] == ds]
        seg_sub = [r for r in sub if r["has_seg_eval"]]
        fails = [r for r in sub if r["is_failure"]]
        seg_fails = [r for r in seg_sub if r["is_failure"]]
        fn_n = sum(1 for r in sub if r["is_fn"])
        fp_n = sum(1 for r in sub if r["is_fp"])
        low_d_n = sum(1 for r in seg_sub if r["is_low_dice"])
        tiny_fail_n = sum(1 for r in fails if r["is_tiny"])
        peri_fail_n = sum(1 for r in fails if r["is_periventricular_midline"])
        blur_fail_n = sum(1 for r in fails if r["is_boundary_blur_proxy"])

        # DS2 bổ sung thống kê 2.000 ảnh no_tumor từ Tuần 5 Hải nếu có
        tax_rows.append({
            "dataset": ds,
            "n_total": len(sub),
            "n_seg_eval": len(seg_sub),
            "n_failures_total": len(fails),
            "fn_missed_tumor": fn_n,
            "fp_false_alarm": fp_n,
            "low_dice_lt65": low_d_n,
            "fail_tiny_tumor": tiny_fail_n,
            "fail_tiny_pct_of_fails": round(100.0 * tiny_fail_n / max(len(fails), 1), 1),
            "fail_periventricular_or_fp": peri_fail_n,
            "fail_periv_pct_of_fails": round(100.0 * peri_fail_n / max(len(fails), 1), 1),
            "fail_boundary_or_blur_proxy": blur_fail_n,
            "fail_blur_pct_of_fails": round(100.0 * blur_fail_n / max(len(fails), 1), 1),
            "seg_fail_rate_pct": round(100.0 * len(seg_fails) / max(len(seg_sub), 1), 2),
        })

    # 2. Bảng phân tầng theo kích thước khối u (chứng minh sụt giảm nghiêm trọng ở u siêu nhỏ)
    size_bins = [
        ("< 0.5% (Cực nhỏ)", 0.0, 0.5),
        ("0.5% – 1.5% (Siêu nhỏ)", 0.5, 1.5),
        ("1.5% – 5.0% (Trung bình)", 1.5, 5.0),
        (">= 5.0% (Lớn)", 5.0, 1e9),
    ]
    size_rows: list[dict[str, Any]] = []
    for ds in DATASET_ORDER:
        seg_sub = [r for r in enriched if r["dataset"] == ds and r["has_seg_eval"] and not np.isnan(r["brain_area_pct"])]
        for label, lo, hi in size_bins:
            grp = [r for r in seg_sub if lo <= r["brain_area_pct"] < hi]
            if not grp:
                continue
            dices = [r["mask_dice"] for r in grp if not np.isnan(r["mask_dice"])]
            bious = [r["box_iou"] for r in grp if not np.isnan(r["box_iou"])]
            hds = [r["hd95_px"] for r in grp if not np.isnan(r["hd95_px"])]
            fn_cnt = sum(1 for r in grp if r["is_fn"])
            fail_cnt = sum(1 for r in grp if r["is_failure"])
            size_rows.append({
                "dataset": ds,
                "size_bin": label,
                "n_samples": len(grp),
                "fn_count": fn_cnt,
                "fn_rate_pct": round(100.0 * fn_cnt / len(grp), 2),
                "mean_box_iou_pct": round(100.0 * float(np.mean(bious)), 2) if bious else "",
                "mean_mask_dice_pct": round(100.0 * float(np.mean(dices)), 2) if dices else "",
                "mean_hd95_px": round(float(np.mean(hds)), 2) if hds else "",
                "failure_rate_pct": round(100.0 * fail_cnt / len(grp), 2),
            })

    # 3. Bảng phân tích vùng sát não thất / đường giữa & FP đối xứng
    spatial_rows: list[dict[str, Any]] = []
    for ds in DATASET_ORDER:
        seg_axco = [
            r for r in enriched
            if r["dataset"] == ds and r["has_seg_eval"] and r["plane_code"] != "sa"
            and not np.isnan(r["midline_dist"]) and not np.isnan(r["cy_norm"])
        ]
        if seg_axco:
            peri = [r for r in seg_axco if r["midline_dist"] <= 0.16 and 0.25 <= r["cy_norm"] <= 0.68]
            lat = [r for r in seg_axco if not (r["midline_dist"] <= 0.16 and 0.25 <= r["cy_norm"] <= 0.68)]
            for zname, grp in [("Vùng sát não thất / đường giữa", peri), ("Vùng bán cầu ngoại vi", lat)]:
                if not grp:
                    continue
                dices = [r["mask_dice"] for r in grp if not np.isnan(r["mask_dice"])]
                bious = [r["box_iou"] for r in grp if not np.isnan(r["box_iou"])]
                fails = sum(1 for r in grp if r["is_failure"])
                spatial_rows.append({
                    "dataset": ds,
                    "zone_or_class": zname,
                    "n_samples": len(grp),
                    "mean_box_iou_pct": round(100.0 * float(np.mean(bious)), 2) if bious else "",
                    "mean_mask_dice_pct": round(100.0 * float(np.mean(dices)), 2) if dices else "",
                    "failure_rate_pct": round(100.0 * fails / len(grp), 2),
                })

    # Bổ sung phân tích chi tiết lớp bệnh trên DS3 (chứng minh Meningioma sát đường giữa/liềm não sụt -13.5% Dice)
    ds3_axco = [r for r in enriched if r["dataset"] == "DS3_BRISC2025" and r["has_seg_eval"] and r["plane_code"] in ("ax", "co")]
    for cname in ("glioma", "meningioma", "pituitary"):
        csub = [r for r in ds3_axco if r["sub_class"] == cname]
        peri = [r for r in csub if r["midline_dist"] <= 0.16 and 0.25 <= r["cy_norm"] <= 0.65]
        lat = [r for r in csub if not (r["midline_dist"] <= 0.16 and 0.25 <= r["cy_norm"] <= 0.65)]
        for zname, grp in [(f"DS3-{cname} (Sát não thất/giữa)", peri), (f"DS3-{cname} (Ngoại vi)", lat)]:
            if grp:
                bious = [r["box_iou"] for r in grp if not np.isnan(r["box_iou"])]
                dices = [r["mask_dice"] for r in grp if not np.isnan(r["mask_dice"])]
                spatial_rows.append({
                    "dataset": "DS3_BRISC2025_Class",
                    "zone_or_class": zname,
                    "n_samples": len(grp),
                    "mean_box_iou_pct": round(100.0 * float(np.mean(bious)), 2) if bious else "",
                    "mean_mask_dice_pct": round(100.0 * float(np.mean(dices)), 2) if dices else "",
                    "failure_rate_pct": round(100.0 * sum(1 for r in grp if r["is_failure"]) / len(grp), 2),
                })

    # Tóm tắt FP trên ảnh no_tumor từ Tuần 5 (đối chiếu với Bilateral Symmetry)
    fp_rows = _read_csv(repo_root / "reports/tuan5/hai/fp_notumor_per_sample.csv")
    fp_summary: dict[str, Any] = {}
    for ds_lbl in ("BRISC2025_Test", "Indk214_DS2_Test", "Indk214_DS2_All"):
        sub = [r for r in fp_rows if r["dataset"] == ds_lbl and _f(r["tumor_prob"], 0.0) >= 0.35]
        if sub:
            fp_summary[ds_lbl] = {
                "n_fp_at_035": len(sub),
                "pred_class_breakdown": dict(Counter(r["pred_class"] for r in sub)),
                "nonempty_post_mask": sum(1 for r in sub if int(r["post_mask_px"]) > 0),
            }

    # 4. Trích xuất Top các ca lỗi đại diện cho cả 4 bộ dữ liệu × 3 nhóm lỗi mục tiêu
    top_cases: list[dict[str, Any]] = []
    for ds in DATASET_ORDER:
        sub = [r for r in enriched if r["dataset"] == ds and r["is_failure"]]
        selected_ids: set[str] = set()
        buckets = [
            ("TINY_TUMOR", [r for r in sub if r["is_tiny"]], lambda x: (0 if x["is_fn"] else 1, x["mask_dice"] if not np.isnan(x["mask_dice"]) else 0.0)),
            ("PERIVENTRICULAR_MIDLINE", [r for r in sub if r["is_periventricular_midline"] and r["sample_id"] not in selected_ids], lambda x: (0 if x["is_fp"] else 1, x["mask_dice"] if not np.isnan(x["mask_dice"]) else -x["tumor_prob"])),
            ("MOTION_BLUR_OR_BOUNDARY", [r for r in sub if r["is_boundary_blur_proxy"] and r["sample_id"] not in selected_ids], lambda x: (-x["hd95_px"] if not np.isnan(x["hd95_px"]) else 0.0, x["mask_dice"] if not np.isnan(x["mask_dice"]) else 1.0)),
        ]
        for bname, cand_list, sort_key in buckets:
            cands = sorted([c for c in cand_list if c["sample_id"] not in selected_ids], key=sort_key)
            for c in cands[:6]:
                selected_ids.add(c["sample_id"])
                top_cases.append({
                    "dataset": c["dataset"],
                    "target_group": bname,
                    "sample_id": c["sample_id"],
                    "img_path": c["img_path"],
                    "mask_path": c["mask_path"],
                    "sub_class": c["sub_class"],
                    "plane_code": c["plane_code"],
                    "tumor_prob": round(c["tumor_prob"], 4) if not np.isnan(c["tumor_prob"]) else "",
                    "box_iou": round(c["box_iou"], 4) if not np.isnan(c["box_iou"]) else "",
                    "mask_dice": round(c["mask_dice"], 4) if not np.isnan(c["mask_dice"]) else "",
                    "hd95_px": round(c["hd95_px"], 2) if not np.isnan(c["hd95_px"]) else "",
                    "brain_area_pct": round(c["brain_area_pct"], 3) if not np.isnan(c["brain_area_pct"]) else "",
                    "midline_dist": round(c["midline_dist"], 3) if not np.isnan(c["midline_dist"]) else "",
                })

    return {
        "taxonomy_rows": tax_rows,
        "size_rows": size_rows,
        "spatial_rows": spatial_rows,
        "fp_summary": fp_summary,
        "top_cases": top_cases,
    }


def _make_synthetic_symmetry_scenarios(size: int = 192) -> list[dict[str, Any]]:
    """Tạo 3 lát cắt phantom MRI chuẩn giải phẫu để trình diễn định lượng Bilateral Symmetry Filtering."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx0, cy0 = size * 0.5, size * 0.5
    skull = (((xx - cx0) / (size * 0.36)) ** 2 + ((yy - cy0) / (size * 0.43)) ** 2) <= 1.0
    parenchyma = np.where(skull, 0.42, 0.02).astype(np.float32)
    # Não thất bên đối xứng hình cánh bướm (tối ở giữa + viền đám rối sáng nhẹ đối xứng tại ±20 px)
    vent_l = np.exp(-(((xx - (cx0 - 15)) / 5.5) ** 2 + ((yy - (cy0 - 6)) / 14.0) ** 2))
    vent_r = np.exp(-(((xx - (cx0 + 15)) / 5.5) ** 2 + ((yy - (cy0 - 6)) / 14.0) ** 2))
    choroid_l = np.exp(-(((xx - (cx0 - 20)) / 4.2) ** 2 + ((yy - (cy0 + 4)) / 4.2) ** 2))
    choroid_r = np.exp(-(((xx - (cx0 + 20)) / 4.2) ** 2 + ((yy - (cy0 + 4)) / 4.2) ** 2))
    base_brain = np.clip(parenchyma - 0.18 * (vent_l + vent_r) + 0.30 * (choroid_l + choroid_r), 0.0, 1.0) * skull

    # Tình huống 1: Não lành (No Tumor) nhưng điểm chú ý ViT bắt nhầm đám rối màng mạch đối xứng bên trái
    sal_fp = np.clip(0.95 * np.exp(-(((xx - (cx0 - 20)) / 9.5) ** 2 + ((yy - (cy0 + 4)) / 9.5) ** 2))
                     + 0.35 * np.exp(-(((xx - (cx0 + 20)) / 9.5) ** 2 + ((yy - (cy0 + 4)) / 9.5) ** 2)), 0.0, 1.0)

    # Tình huống 2: U Glioma bất đối xứng cạnh não thất bên phải
    tumor_uni = 0.48 * np.exp(-(((xx - (cx0 + 24)) / 11.0) ** 2 + ((yy - (cy0 - 6)) / 12.0) ** 2))
    img_uni = np.clip(base_brain + tumor_uni, 0.0, 1.0) * skull
    sal_uni = np.clip(0.95 * np.exp(-(((xx - (cx0 + 24)) / 12.5) ** 2 + ((yy - (cy0 - 6)) / 13.5) ** 2))
                      + 0.30 * np.exp(-(((xx - (cx0 - 20)) / 9.0) ** 2 + ((yy - (cy0 + 4)) / 9.0) ** 2)), 0.0, 1.0)

    # Tình huống 3: U tuyến yên đối xứng trực tâm trên đường giữa (cần Midline Guard bảo vệ)
    tumor_mid = 0.50 * np.exp(-(((xx - cx0) / 8.5) ** 2 + ((yy - (cy0 + 12)) / 8.5) ** 2))
    img_mid = np.clip(base_brain + tumor_mid, 0.0, 1.0) * skull
    sal_mid = np.clip(0.96 * np.exp(-(((xx - cx0) / 10.0) ** 2 + ((yy - (cy0 + 12)) / 10.0) ** 2)), 0.0, 1.0)

    return [
        {"title": "Ca A: Não lành đối xứng\n(Vùng sáng não thất -> FP giả)", "image": base_brain, "saliency": sal_fp, "guard": True},
        {"title": "Ca B: U cạnh não thất\n(Lệch một bên bán cầu)", "image": img_uni, "saliency": sal_uni, "guard": True},
        {"title": "Ca C: U đường giữa\n(Tuyến yên -> Midline Guard)", "image": img_mid, "saliency": sal_mid, "guard": True},
    ]


def plot_offline_figures(
    enriched: list[dict[str, Any]],
    tables: dict[str, Any],
    fig_dir: Path,
) -> dict[str, Any]:
    """Vẽ 3 biểu đồ phân tích Tuần 6 và tính chỉ số demo Bilateral Symmetry Filtering."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.8, "axes.titlesize": 11.0})

    # --- Fig 1: Tổng hợp tỷ lệ lỗi & đóng góp của 3 nhóm ca lỗi trên 4 bộ dữ liệu ---
    tax = tables["taxonomy_rows"]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=200)
    fig.suptitle(
        "Phân tích Failure Cases trên 4 Bộ Dữ liệu MRI (Tuần 6 — Nguyễn Thanh Hải)",
        fontsize=13.2, fontweight="bold", y=0.98,
    )

    xs = np.arange(len(tax))
    labels = [DATASET_LABELS[r["dataset"]] for r in tax]
    fn_r = [100.0 * r["fn_missed_tumor"] / max(r["n_total"], 1) for r in tax]
    fp_r = [100.0 * r["fp_false_alarm"] / max(r["n_total"], 1) for r in tax]
    seg_fr = [r["seg_fail_rate_pct"] for r in tax]

    w = 0.26
    b1 = axes[0].bar(xs - w, fn_r, w, color="#DC2626", label="Bỏ sót u — FN (% toàn tập)")
    b2 = axes[0].bar(xs, fp_r, w, color="#D97706", label="Báo giả — FP (% toàn tập)")
    b3 = axes[0].bar(xs + w, seg_fr, w, color="#2563EB", label="Lỗi phân vùng Dice<65%/HD95>40 (% tập seg)")
    for bars in (b1, b2, b3):
        for b in bars:
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}%",
                         ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axes[0].set_xticks(xs); axes[0].set_xticklabels(labels, fontweight="bold")
    axes[0].set_ylim(0, max(max(fn_r + fp_r + seg_fr), 10) * 1.25)
    axes[0].set_ylabel("Tỷ lệ lỗi (%)"); axes[0].grid(axis="y", ls="--", alpha=0.3); axes[0].legend(fontsize=8.3)
    axes[0].set_title("(a) Tỷ lệ FN, FP và Lỗi Phân vùng trên 4 Bộ dữ liệu", fontweight="bold")

    tiny_p = [r["fail_tiny_pct_of_fails"] for r in tax]
    peri_p = [r["fail_periv_pct_of_fails"] for r in tax]
    blur_p = [r["fail_blur_pct_of_fails"] for r in tax]
    b4 = axes[1].bar(xs - w, tiny_p, w, color="#7C3AED", label="1. U siêu nhỏ (< 1.5% vùng não)")
    b5 = axes[1].bar(xs, peri_p, w, color="#059669", label="2. Sát não thất / đường giữa & FP")
    b6 = axes[1].bar(xs + w, blur_p, w, color="#0284C7", label="3. Sai lệch biên / nghi mờ nhiễu")
    for bars in (b4, b5, b6):
        for b in bars:
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%",
                         ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axes[1].set_xticks(xs); axes[1].set_xticklabels(labels, fontweight="bold")
    axes[1].set_ylim(0, 108); axes[1].set_ylabel("Tỷ trọng trong Tổng ca lỗi (% — có giao nhau)")
    axes[1].grid(axis="y", ls="--", alpha=0.3); axes[1].legend(fontsize=8.3, loc="upper right")
    axes[1].set_title("(b) Đóng góp của 3 Nhóm Failure Cases Mục tiêu", fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "fig1_4datasets_failure_taxonomy.png", dpi=200)
    plt.close(fig)

    # --- Fig 2: Sụt giảm Dice theo kích thước khối u & Mật độ vị trí (cx, cy) vùng não thất ---
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=200)
    fig.suptitle(
        "Phân tích Định lượng Ảnh hưởng Kích thước Khối u & Vị trí Sát Não thất / Đường giữa",
        fontsize=13.0, fontweight="bold", y=0.98,
    )

    bin_order = ["< 0.5% (Cực nhỏ)", "0.5% – 1.5% (Siêu nhỏ)", "1.5% – 5.0% (Trung bình)", ">= 5.0% (Lớn)"]
    bin_short = ["<0.5%", "0.5–1.5%", "1.5–5%", ">=5%"]
    ds_colors = {"DS1_Navoneel": "#DC2626", "DS2_indk214": "#7C3AED", "DS3_BRISC2025": "#059669", "DS4_BraTS2020": "#2563EB"}
    size_rows = tables["size_rows"]
    y_offsets = {"DS1_Navoneel": 6, "DS2_indk214": -13, "DS3_BRISC2025": 6, "DS4_BraTS2020": 7}
    for ds in DATASET_ORDER:
        pts_x, pts_y = [], []
        for idx_b, bname in enumerate(bin_order):
            match = [r for r in size_rows if r["dataset"] == ds and r["size_bin"] == bname]
            if match and match[0]["mean_mask_dice_pct"] != "":
                pts_x.append(idx_b)
                pts_y.append(float(match[0]["mean_mask_dice_pct"]))
        if pts_x:
            axes[0].plot(pts_x, pts_y, marker="o", lw=2.3, ms=7, color=ds_colors[ds], label=ds.replace("_", " "))
            for xi, yi in zip(pts_x, pts_y):
                dy_off = -13 if (ds == "DS3_BRISC2025" and xi == 2) else y_offsets.get(ds, 6)
                axes[0].annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, dy_off), ha="center", fontsize=8.0, color=ds_colors[ds], fontweight="bold")

    axes[0].axvspan(-0.2, 1.35, color="#FEF3C7", alpha=0.55, label="Vùng u siêu nhỏ (< 1.5%)")
    axes[0].set_xticks(range(len(bin_short))); axes[0].set_xticklabels(bin_short, fontweight="bold")
    axes[0].set_xlabel("Tỷ lệ diện tích khối u so với vùng não"); axes[0].set_ylabel("Mean Mask Dice (%)")
    axes[0].set_ylim(5, 102); axes[0].grid(True, ls="--", alpha=0.3); axes[0].legend(fontsize=8.2, loc="lower right")
    axes[0].set_title("(a) Đường cong sụt giảm Mask Dice ở nhóm U siêu nhỏ", fontweight="bold")

    # Panel (b): Phân bố vị trí (cx, cy) của các ca lỗi Axial/Coronal & Vùng não thất
    ax1 = axes[1]
    fail_pts = [
        r for r in enriched
        if r["is_failure"] and r["has_tumor"] == 1 and r["plane_code"] != "sa"
        and not np.isnan(r["cx_norm"]) and not np.isnan(r["cy_norm"])
    ]
    for ds in DATASET_ORDER:
        sub = [r for r in fail_pts if r["dataset"] == ds]
        if sub:
            ax1.scatter(
                [r["cx_norm"] for r in sub], [r["cy_norm"] for r in sub],
                s=16, alpha=0.45, color=ds_colors[ds], label=f"{ds.replace('_', ' ')} (n={len(sub)})",
            )
    # Vẽ khung vùng sát não thất / đường giữa
    rect = plt.Rectangle((0.34, 0.25), 0.32, 0.43, fill=True, facecolor="#10B981", alpha=0.12, edgecolor="#059669", lw=1.8, ls="--", label="Vùng sát não thất / đường giữa")
    ax1.add_patch(rect)
    ax1.axvline(0.5, color="#111827", ls=":", lw=1.3, label="Trục đối xứng đường giữa (x=0.5)")
    ax1.set_xlim(0.05, 0.95); ax1.set_ylim(0.95, 0.05)  # Đảo trục Y đúng chuẩn tọa độ ảnh
    ax1.set_xlabel("Tọa độ ngang chuẩn hóa trong hộp sọ (cx_norm)")
    ax1.set_ylabel("Tọa độ dọc chuẩn hóa trong hộp sọ (cy_norm)")
    ax1.grid(True, ls="--", alpha=0.3); ax1.legend(fontsize=7.8, loc="lower right")
    ax1.set_title("(b) Phân bố Tọa độ Ca lỗi Phân vùng (Axial/Coronal) quanh Đường giữa", fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "fig2_tiny_vs_midline_quantitative.png", dpi=200)
    plt.close(fig)

    # --- Fig 3: Prototype Bilateral Symmetry Filtering trên 3 kịch bản MRI chuẩn ---
    scenarios = _make_synthetic_symmetry_scenarios()
    demo_stats: list[dict[str, Any]] = []
    fig, axes = plt.subplots(3, 4, figsize=(14.5, 10.0), dpi=190)
    fig.suptitle(
        "Nguyên lý & Prototype Bộ lọc Bilateral Symmetry Filtering (`utils/symmetry_filter.py`)",
        fontsize=13.2, fontweight="bold", y=0.985,
    )
    col_titles = ["1. Ảnh MRI & Trục đối xứng", "2. Bản đồ Bất đối xứng A(x,y)", "3. Saliency Trước Lọc", "4. Saliency Sau Bilateral Filter"]

    for row_idx, sc in enumerate(scenarios):
        cfg = SymmetryFilterConfig(enable_midline_guard=sc["guard"])
        filtered, asym_map, diag = apply_bilateral_symmetry_filter(sc["image"], sc["saliency"], config=cfg)
        demo_stats.append({"scenario": sc["title"], **diag.to_dict()})

        panels = [
            (sc["image"], "gray", None),
            (asym_map, "inferno", (0, 1)),
            (sc["saliency"], "jet", (0, 1)),
            (filtered, "jet", (0, 1)),
        ]
        for col_idx, (arr, cmap, clim) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            if col_idx >= 2:
                ax.imshow(sc["image"], cmap="gray")
                ax.imshow(arr, cmap=cmap, alpha=0.55, vmin=0.0, vmax=1.0)
            else:
                ax.imshow(arr, cmap=cmap, vmin=clim[0] if clim else None, vmax=clim[1] if clim else None)
            if col_idx == 0:
                ax.axvline(diag.midline_x, color="#22D3EE", ls="--", lw=1.4)
                ax.set_ylabel(sc["title"], fontsize=8.5, fontweight="bold")
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=9.8, fontweight="bold")
            if col_idx == 3:
                tag = "FP ĐỐI XỨNG (DẬP TẮT)" if diag.is_bilateral_fp_suspect else ("MIDLINE GUARD" if diag.used_midline_guard else "GIỮ U BẤT ĐỐI XỨNG")
                ax.text(
                    0.5, 0.06,
                    f"{tag}\nSuy giảm đỉnh: {diag.peak_suppression_ratio*100:.1f}% | Năng lượng giữ: {diag.saliency_energy_retained*100:.1f}%",
                    transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5, color="white",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#111827", alpha=0.78),
                )
            ax.set_xticks([]); ax.set_yticks([])

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(fig_dir / "fig3_bilateral_symmetry_concept_and_demo.png", dpi=190)
    plt.close(fig)

    return {"demo_symmetry_stats": demo_stats}


def run_real_mri_colab_audit(
    repo_root: Path,
    enriched: list[dict[str, Any]],
    tables: dict[str, Any],
    out_dir: Path,
    fig_dir: Path,
    max_per_group: int = 8,
) -> dict[str, Any]:
    """Chạy trên Google Colab (khi đã tải 4 tập ảnh MRI): đo chất lượng nhiễu chuyển động thật & test Symmetry Filter."""
    fp_rows = _read_csv(repo_root / "reports/tuan5/hai/fp_notumor_per_sample.csv")
    ds3_ann = {Path(r["img_path"]).name: r["img_path"] for r in _read_json(repo_root / "dataset/ds3_annotations.json")}
    ds2_ann = {Path(r["img_path"]).stem: r["img_path"] for r in _read_json(repo_root / "dataset/ds2_annotations.json")}

    # Thu thập ảnh đại diện cho 3 nhóm lỗi ở mỗi dataset nếu file ảnh thật tồn tại
    quality_rows: list[dict[str, Any]] = []
    sym_eval_rows: list[dict[str, Any]] = []
    grid_cells: dict[tuple[str, str], dict[str, Any]] = {}

    for ds in DATASET_ORDER:
        sub = [r for r in enriched if r["dataset"] == ds and r["img_path"] and (repo_root / r["img_path"]).is_file()]
        if not sub:
            continue

        # Nhóm đối chứng sạch để làm mốc Laplacian / Ghosting trên từng bộ dữ liệu
        healthy_ok = [r for r in sub if not r["is_failure"]][:20]
        fail_tiny = [r for r in sub if r["is_failure"] and r["is_tiny"]][:max_per_group]
        fail_peri = [r for r in sub if r["is_failure"] and r["is_periventricular_midline"]][:max_per_group]
        fail_bound = sorted(
            [r for r in sub if r["is_failure"] and not r["is_tiny"]],
            key=lambda x: x["mask_dice"] if not np.isnan(x["mask_dice"]) else 1.0,
        )[:40]

        # Quét chất lượng ảnh thật để tìm các ca nhiễu chuyển động / mờ biên rõ rệt nhất
        scored_bound = []
        for group_tag, cand_list in [("CONTROL_OK", healthy_ok), ("TINY_TUMOR", fail_tiny), ("PERIVENTRICULAR_MIDLINE", fail_peri), ("BOUNDARY_CANDIDATE", fail_bound)]:
            for rec in cand_list:
                img_p = repo_root / rec["img_path"]
                img = _read_gray_pil(img_p)
                qm = compute_mri_quality_metrics(img)
                row = {
                    "dataset": ds,
                    "group": group_tag,
                    "sample_id": rec["sample_id"],
                    "img_path": rec["img_path"],
                    "mask_dice": round(rec["mask_dice"], 4) if not np.isnan(rec["mask_dice"]) else "",
                    **qm.to_dict(),
                }
                quality_rows.append(row)
                if group_tag == "BOUNDARY_CANDIDATE":
                    scored_bound.append((qm.blur_motion_score, -qm.ghosting_ratio, rec, img, qm))

        # Chọn ca mờ / nhiễu chuyển động nặng nhất cho lưới ảnh
        scored_bound.sort(key=lambda x: (x[0], x[1]))
        if fail_tiny:
            t_rec = fail_tiny[0]
            grid_cells[(ds, "TINY_TUMOR")] = {"rec": t_rec, "img": _read_gray_pil(repo_root / t_rec["img_path"])}
        if fail_peri:
            p_rec = fail_peri[0]
            grid_cells[(ds, "PERIVENTRICULAR_MIDLINE")] = {"rec": p_rec, "img": _read_gray_pil(repo_root / p_rec["img_path"])}
        if scored_bound:
            _, _, m_rec, m_img, m_qm = scored_bound[0]
            grid_cells[(ds, "MOTION_BLUR")] = {"rec": m_rec, "img": m_img, "qm": m_qm}

        # Chạy thử nghiệm Bilateral Symmetry Filtering trên ảnh thật:
        #   - Ca có u cạnh não thất / lệch bán cầu (kỳ vọng giữ >70% bất đối xứng)
        #   - Ca FP no_tumor (kỳ vọng dập tắt điểm nóng đối xứng)
        for p_rec in fail_peri[:6]:
            img = _read_gray_pil(repo_root / p_rec["img_path"]).astype(np.float32) / 255.0
            h, w = img.shape
            sal = np.zeros((h, w), dtype=np.float32)
            # Tạo saliency proxy tại vùng ROI hoặc tâm khối u nếu có
            cy_px = int(np.clip((p_rec["cy_norm"] if not np.isnan(p_rec["cy_norm"]) else 0.5) * h, 0, h - 1))
            cx_px = int(np.clip((p_rec["cx_norm"] if not np.isnan(p_rec["cx_norm"]) else 0.5) * w, 0, w - 1))
            cv2.circle(sal, (cx_px, cy_px), max(8, min(h, w) // 10), 1.0, -1)
            sal = cv2.GaussianBlur(sal, (0, 0), max(3.0, min(h, w) * 0.04))
            _, asym_m, diag = apply_bilateral_symmetry_filter(img, sal)
            sym_eval_rows.append({
                "dataset": ds,
                "case_type": "PERIVENTRICULAR_FAIL" if p_rec["has_tumor"] == 1 else "NO_TUMOR_FP",
                "sample_id": p_rec["sample_id"],
                "sub_class": p_rec["sub_class"],
                **diag.to_dict(),
            })

    # Thêm các ca FP no_tumor thật từ DS2 & BRISC 2025 để test dập tắt FP đối xứng
    for r in fp_rows:
        if _f(r["tumor_prob"], 0.0) < 0.35:
            continue
        rel = ds3_ann.get(r["file"]) if r["dataset"].startswith("BRISC") else ds2_ann.get(Path(r["file"]).stem)
        if rel and (repo_root / rel).is_file():
            img = _read_gray_pil(repo_root / rel).astype(np.float32) / 255.0
            # Thử nghiệm với điểm nóng giả lập vùng đám rối / não thất đối xứng (1/3 trung tâm)
            h, w = img.shape
            sal = np.zeros((h, w), dtype=np.float32)
            cv2.circle(sal, (int(w * 0.42), int(h * 0.46)), max(8, w // 12), 1.0, -1)
            cv2.circle(sal, (int(w * 0.58), int(h * 0.46)), max(8, w // 12), 0.7, -1)
            sal = cv2.GaussianBlur(sal, (0, 0), max(3.0, w * 0.03))
            _, _, diag = apply_bilateral_symmetry_filter(img, sal)
            sym_eval_rows.append({
                "dataset": r["dataset"],
                "case_type": f"FP_{r['pred_class']}",
                "sample_id": r["file"],
                "sub_class": "no_tumor",
                **diag.to_dict(),
            })

    if quality_rows:
        _save_csv(out_dir / "failure_real_mri_quality_metrics.csv", quality_rows)
    if sym_eval_rows:
        _save_csv(out_dir / "bilateral_symmetry_real_mri_eval.csv", sym_eval_rows)

    # Vẽ lưới ảnh MRI thật 4 bộ dữ liệu × 3 nhóm lỗi + bản đồ bất đối xứng
    if grid_cells:
        cats = [("TINY_TUMOR", "1. U siêu nhỏ"), ("PERIVENTRICULAR_MIDLINE", "2. U sát não thất / FP"), ("MOTION_BLUR", "3. Mờ biên / Nhiễu chuyển động")]
        fig, axes = plt.subplots(len(DATASET_ORDER), 3, figsize=(12.5, 14.5), dpi=180)
        fig.suptitle(
            "Ảnh MRI Thật Các Ca Failure Case Điển Hình trên 4 Bộ Dữ Liệu (Colab Audit)",
            fontsize=13.0, fontweight="bold", y=0.99,
        )
        for ri, ds in enumerate(DATASET_ORDER):
            for ci, (ckey, clbl) in enumerate(cats):
                ax = axes[ri, ci]
                cell = grid_cells.get((ds, ckey))
                if cell:
                    ax.imshow(cell["img"], cmap="gray")
                    rec = cell["rec"]
                    d_txt = f"Dice={rec['mask_dice']*100:.1f}%" if not np.isnan(rec["mask_dice"]) else f"P={rec['tumor_prob']:.2f}"
                    extra = f"\nBlur={cell['qm'].blur_motion_score:.2f}" if "qm" in cell else (f"\nArea={rec['brain_area_pct']:.2f}%" if not np.isnan(rec["brain_area_pct"]) else "")
                    ax.set_title(f"{ds.replace('_', ' ')} | {clbl}\n{Path(rec['sample_id']).name[:26]} ({d_txt}){extra}", fontsize=8.3)
                else:
                    ax.text(0.5, 0.5, "Không có ảnh\ntrong cache", ha="center", va="center")
                ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout(rect=[0, 0, 1, 0.965])
        fig.savefig(fig_dir / "fig4_real_mri_failure_grid_3categories.png", dpi=180)
        plt.close(fig)

    return {
        "n_real_quality_checked": len(quality_rows),
        "n_real_symmetry_checked": len(sym_eval_rows),
        "has_fig4_real_grid": (fig_dir / "fig4_real_mri_failure_grid_3categories.png").is_file(),
    }


def _save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if not rows:
        tmp.write_text("", encoding="utf-8")
        tmp.replace(path)
        return
    with tmp.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _load_existing_real_mri_extras(out_dir: Path, fig_dir: Path) -> dict[str, Any] | None:
    """Tải lại kết quả kiểm định ảnh MRI thật đã chạy trên Colab (nếu tồn tại) để không ghi đè mất Mục 4 khi chạy offline."""
    q_csv = out_dir / "failure_real_mri_quality_metrics.csv"
    s_csv = out_dir / "bilateral_symmetry_real_mri_eval.csv"
    fig4 = fig_dir / "fig4_real_mri_failure_grid_3categories.png"
    if not (q_csv.is_file() and s_csv.is_file() and fig4.is_file()):
        return None
    q_rows = _read_csv(q_csv)
    s_rows = _read_csv(s_csv)
    if not q_rows and not s_rows:
        return None

    quality_table: list[dict[str, Any]] = []
    for ds in DATASET_ORDER:
        ctrl = [r for r in q_rows if r.get("dataset") == ds and r.get("group") == "CONTROL_OK"]
        bnd = [r for r in q_rows if r.get("dataset") == ds and r.get("group") == "BOUNDARY_CANDIDATE"]
        if not (ctrl and bnd):
            continue
        c_lap = float(np.mean([_f(r["laplacian_var"], 0.0) for r in ctrl]))
        b_lap = float(np.mean([_f(r["laplacian_var"], 0.0) for r in bnd]))
        c_gh = float(np.mean([_f(r["ghosting_ratio"], 0.0) for r in ctrl]))
        b_gh = float(np.mean([_f(r["ghosting_ratio"], 0.0) for r in bnd]))
        quality_table.append({
            "dataset": ds.replace("_", " "),
            "n_ctrl": len(ctrl),
            "n_bnd": len(bnd),
            "ctrl_lap": c_lap,
            "bnd_lap": b_lap,
            "ctrl_ghost": c_gh,
            "bnd_ghost": b_gh,
        })

    fp_sym = [r for r in s_rows if r.get("sub_class") == "no_tumor"]
    tum_sym = [r for r in s_rows if r.get("sub_class") != "no_tumor"]
    return {
        "n_real_quality_checked": len(q_rows),
        "n_real_symmetry_checked": len(s_rows),
        "has_fig4_real_grid": True,
        "quality_table": quality_table,
        "fp_sym_stats": {
            "n": len(fp_sym),
            "mean_peak_supp_pct": round(100.0 * float(np.mean([_f(r["peak_suppression_ratio"], 0.0) for r in fp_sym])), 1) if fp_sym else 0.0,
            "mean_roi_asym": round(float(np.mean([_f(r["roi_mean_asymmetry"], 0.0) for r in fp_sym])), 3) if fp_sym else 0.0,
            "n_flagged": sum(1 for r in fp_sym if _parse_bool(r.get("is_bilateral_fp_suspect"))),
        },
        "tumor_sym_stats": {
            "n": len(tum_sym),
            "mean_peak_supp_pct": round(100.0 * float(np.mean([_f(r["peak_suppression_ratio"], 0.0) for r in tum_sym])), 1) if tum_sym else 0.0,
            "n_midline_guard": sum(1 for r in tum_sym if _parse_bool(r.get("used_midline_guard"))),
            "n_flagged": sum(1 for r in tum_sym if _parse_bool(r.get("is_bilateral_fp_suspect"))),
        },
    }


def build_markdown_report(
    tables: dict[str, Any],
    offline_extras: dict[str, Any],
    online_extras: dict[str, Any] | None,
    report_path: Path,
    enriched: list[dict[str, Any]] | None = None,
) -> str:
    """Xuất báo cáo kỹ thuật Tuần 6 bằng tiếng Việt cho Nguyễn Thanh Hải."""
    tax = tables["taxonomy_rows"]
    sz = tables["size_rows"]
    sp = tables["spatial_rows"]
    fp_sum = tables["fp_summary"]
    demo = offline_extras["demo_symmetry_stats"]

    lines = [
        "# BÁO CÁO TUẦN 6 — Phân tích Failure Cases trên 4 Bộ Dữ liệu MRI & Hướng phát triển Bilateral Symmetry Filtering\n",
        "**Thành viên phụ trách:** Nguyễn Thanh Hải (`Nguyen_Thanh_Hai_tuan6`)  ",
        "**Phạm vi dữ liệu kiểm chứng:** Tổng hợp toàn bộ **`8.689` lát cắt kiểm thử End-to-End Tuần 5** trên cả 4 bộ dữ liệu (`DS1: Navoneel 253 ảnh / 40 mask chuẩn`, `DS2: indk214 1.361 ảnh / 329 seg + 2.000 ảnh no_tumor`, `DS3: BRISC 2025 900 ảnh`, `DS4: BraTS2020 6.175 lát cắt / 55 ca`).\n",
        "---\n",
        "## 1. Tổng hợp Phân bố Failure Cases trên 4 Bộ Dữ liệu\n",
        "| Bộ Dữ liệu | Tổng mẫu kiểm thử | Tập phân vùng | Tổng ca lỗi | Bỏ sót u (`FN`) | Báo giả (`FP`) | `Mask Dice < 65%` | 1. U siêu nhỏ (`<1.5%`) | 2. Sát não thất / đường giữa & FP | 3. Sai lệch biên / nghi mờ nhiễu |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in tax:
        lines.append(
            f"| **{r['dataset'].replace('_', ' ')}** | {r['n_total']:,} | {r['n_seg_eval']:,} | {r['n_failures_total']:,} | "
            f"{r['fn_missed_tumor']} | {r['fp_false_alarm']} | {r['low_dice_lt65']} | "
            f"{r['fail_tiny_tumor']} ({r['fail_tiny_pct_of_fails']}%) | "
            f"{r['fail_periventricular_or_fp']} ({r['fail_periv_pct_of_fails']}%) | "
            f"{r['fail_boundary_or_blur_proxy']} ({r['fail_blur_pct_of_fails']}%) |"
        )
    lines.append(
        "\n> **Quy ước đối chiếu với `eval/extract_failure_cases.py` (`reports/tuan6/BAO_CAO_TUAN6_QUYET.md`):** "
        "Bảng trên tính cột `Mask Dice < 65%` trên **toàn bộ mẫu phân vùng (All-Tumor, bao gồm cả ca `FN` bị phạt `Dice = 0`)**, "
        "dùng mẫu số **diện tích vùng não sau cắt sọ (`crop_box`)** để xác định u siêu nhỏ (`< 1.5%`) trên `DS2` (`27` ca lỗi), "
        "và áp ngưỡng **`HD95 > 40 px`** trên `DS3`. Trong khi đó, `eval/extract_failure_cases.py` thống kê `low_dice_lt65` riêng cho nhóm **Detected TP** "
        "(`DS1 = 13`, `DS3 = 89`, `DS4 = 297`, cộng lần lượt `3`, `3`, `189` ca `FN` sẽ khớp tuyệt đối `16`, `92`, `486`), "
        "dùng diện tích ảnh gốc `512×512` cho `DS2` (`42` ca) và ngưỡng `HD95 > 50 px` (`64` ca).\n"
    )
    lines.append("\n![Phân bố Failure Cases trên 4 bộ dữ liệu](../../../image/tuan6/hai/fig1_4datasets_failure_taxonomy.png)\n")

    lines.extend([
        "---\n",
        "## 2. Phân tích Sâu 3 Nhóm Failure Case Trọng tâm\n",
        "### 2.1. Nhóm 1 — Khối u Siêu nhỏ (`Tiny Tumor`, `< 1.5%` diện tích não)\n",
        "**Cơ chế gây lỗi:** Ảnh đầu vào Nhánh 1 (`ViT-LoRA`) bị co về `224×224` chia thành lưới patch `16×16 px` (`14×14` token). Một khối u `< 0.5%` diện tích não chỉ chiếm khoảng **`< 1` token**, làm suy giảm mạnh điểm chú ý Self-Attention → tăng tỷ lệ ngắt sớm nhầm (`FN`) ở các lát cắt cực biên (đỉnh/đáy khối u trên BraTS2020) và làm sai lệch hồi quy hộp (`Box IoU`), kéo theo `Mask Dice` sụt mạnh:\n",
        "| Bộ Dữ liệu | Phân tầng kích thước | Số mẫu | Bỏ sót (`FN`) | `Box IoU` TB (%) | `Mask Dice` TB (%) | `HD95` TB (px) | Tỷ lệ lỗi (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in sz:
        biou = f"{r['mean_box_iou_pct']:.2f}%" if r["mean_box_iou_pct"] != "" else "—"
        hd = f"{r['mean_hd95_px']:.2f}" if r["mean_hd95_px"] != "" else "—"
        lines.append(
            f"| {r['dataset'].replace('_', ' ')} | {r['size_bin']} | {r['n_samples']:,} | {r['fn_count']} ({r['fn_rate_pct']}%) | "
            f"{biou} | **{r['mean_mask_dice_pct']:.2f}%** | {hd} | {r['failure_rate_pct']}% |"
        )
    def _size_row(ds_key: str, bin_label: str) -> dict[str, Any] | None:
        return next((row for row in sz if row["dataset"] == ds_key and row["size_bin"] == bin_label), None)

    ds4_lt05 = _size_row("DS4_BraTS2020", "< 0.5% (Cực nhỏ)")
    ds4_mid = _size_row("DS4_BraTS2020", "1.5% – 5.0% (Trung bình)")
    ds1_lt05 = _size_row("DS1_Navoneel", "< 0.5% (Cực nhỏ)")
    ds1_05_15 = _size_row("DS1_Navoneel", "0.5% – 1.5% (Siêu nhỏ)")
    ds1_ge5 = _size_row("DS1_Navoneel", ">= 5.0% (Lớn)")
    ds3_lt05 = _size_row("DS3_BRISC2025", "< 0.5% (Cực nhỏ)")
    ds3_mid = _size_row("DS3_BRISC2025", "1.5% – 5.0% (Trung bình)")

    ds1_tiny_dice_str = "—"
    if enriched:
        ds1_tiny_vals = [
            r["mask_dice"] for r in enriched
            if r["dataset"] == "DS1_Navoneel" and r["has_seg_eval"]
            and not np.isnan(r["brain_area_pct"]) and r["brain_area_pct"] < 1.5
            and not np.isnan(r["mask_dice"])
        ]
        if ds1_tiny_vals:
            ds1_tiny_dice_str = f"{float(np.mean(ds1_tiny_vals)) * 100.0:.2f}%"
    elif ds1_lt05 and ds1_05_15:
        n_tot = ds1_lt05["n_samples"] + ds1_05_15["n_samples"]
        w_mean = (
            ds1_lt05["n_samples"] * float(ds1_lt05["mean_mask_dice_pct"])
            + ds1_05_15["n_samples"] * float(ds1_05_15["mean_mask_dice_pct"])
        ) / max(n_tot, 1)
        ds1_tiny_dice_str = f"{w_mean:.2f}%"

    ds4_lt05_n = f"{ds4_lt05['n_samples']:,}" if ds4_lt05 else "0"
    ds4_lt05_d = f"{float(ds4_lt05['mean_mask_dice_pct']):.2f}%" if ds4_lt05 else "—"
    ds4_mid_d = f"{float(ds4_mid['mean_mask_dice_pct']):.2f}%" if ds4_mid else "—"
    ds1_ge5_d = f"{float(ds1_ge5['mean_mask_dice_pct']):.2f}%" if ds1_ge5 else "—"
    ds3_lt05_d = f"{float(ds3_lt05['mean_mask_dice_pct']):.2f}%" if ds3_lt05 else "—"
    ds3_mid_d = f"{float(ds3_mid['mean_mask_dice_pct']):.2f}%" if ds3_mid else "—"

    lines.extend([
        f"\n- **Bằng chứng nổi bật:** Trên **`DS4 BraTS2020`**, nhóm `< 0.5%` (`{ds4_lt05_n}` lát biên) tụt xuống **`{ds4_lt05_d}` Dice** (so với **`{ds4_mid_d}`** ở nhóm `1.5%–5%`); trên **`DS1 Navoneel-40`**, nhóm `< 1.5%` chỉ đạt **`{ds1_tiny_dice_str}` Dice** so với **`{ds1_ge5_d}`** ở nhóm `>= 5%`; trên **`DS3 BRISC 2025`**, nhóm `< 0.5%` giảm xuống **`{ds3_lt05_d}`** so với **`{ds3_mid_d}`** ở `1.5%–5%`.\n",
        "### 2.2. Nhóm 2 — U sát Não thất / Đường giữa & Dương tính giả (`Periventricular & Symmetric FP`)\n",
        "**Cơ chế gây lỗi:** Vùng quanh não thất bên và liềm não trung tâm chứa dịch não tủy (CSF), đám rối màng mạch tăng tín hiệu và các nếp vỏ đối xứng. Điều này gây 2 hệ quả ngược chiều:\n",
        "1. **Trên lát cắt có u sát não thất / liềm não:** Cường độ dịch não tủy hoặc mạch máu sát đường giữa dễ gây nhiễu ranh giới khiến hộp/mask lan vào khoang não thất.\n",
        "2. **Trên lát cắt lành (`no_tumor`):** Đám rối màng mạch hoặc cấu trúc đối xứng vùng yên bướm/liềm não đánh lừa Nhánh 1 vượt ngưỡng `τ = 0.35`, buộc MedSAM vẽ mask giả (`100%` ca vượt cổng sinh mask giả khác rỗng).\n",
        "| Nhóm / Bộ Dữ liệu | Vùng vị trí | Số mẫu | `Box IoU` TB (%) | `Mask Dice` TB (%) | Tỷ lệ lỗi (%) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for r in sp:
        biou = f"{r['mean_box_iou_pct']:.2f}%" if r["mean_box_iou_pct"] != "" else "—"
        lines.append(
            f"| {r['dataset'].replace('_', ' ')} | {r['zone_or_class']} | {r['n_samples']:,} | {biou} | **{r['mean_mask_dice_pct']:.2f}%** | {r['failure_rate_pct']}% |"
        )
    if fp_sum:
        lines.append("\n- **Phân tích lớp bị báo giả (`FP @ τ = 0.35`) trên tập `no_tumor`:**")
        for ds_lbl, info in fp_sum.items():
            bd = info["pred_class_breakdown"]
            top_cls = sorted(bd.items(), key=lambda kv: (-kv[1], kv[0]))
            dom_txt = ", ".join(f"**{k}** ({v})" for k, v in top_cls[:2])
            lines.append(
                f"  - `{ds_lbl}`: **`{info['n_fp_at_035']}` ca FP** (`{info['nonempty_post_mask']}/{info['n_fp_at_035']}` sinh mask giả khác rỗng) "
                f"— phân bố nhãn Nhánh 1 dự đoán nhầm: `{bd}` (tập trung nhiều nhất ở {dom_txt})."
            )
    lines.append("\n![Định lượng u siêu nhỏ và tọa độ vùng đường giữa](../../../image/tuan6/hai/fig2_tiny_vs_midline_quantitative.png)\n")

    ds3_seg_enr = [r for r in (enriched or []) if r["dataset"] == "DS3_BRISC2025" and r["has_seg_eval"]]
    ds4_seg_enr = [r for r in (enriched or []) if r["dataset"] == "DS4_BraTS2020" and r["has_seg_eval"]]

    def _cls_fail_str(rows_seg: list[dict[str, Any]], cls_key: str) -> str:
        sub = [r for r in rows_seg if r["sub_class"] == cls_key]
        nf = sum(1 for r in sub if r["is_failure"])
        pct = 100.0 * nf / max(len(sub), 1)
        return f"{nf} / {len(sub)} = {pct:.1f}%"

    ds3_gl_str = _cls_fail_str(ds3_seg_enr, "glioma")
    ds3_me_str = _cls_fail_str(ds3_seg_enr, "meningioma")
    ds3_pi_str = _cls_fail_str(ds3_seg_enr, "pituitary")
    ds3_hd40_n = sum(1 for r in ds3_seg_enr if not np.isnan(r["hd95_px"]) and r["hd95_px"] > 40.0)
    ds3_goodbox_lowdice_n = sum(
        1 for r in ds3_seg_enr
        if not np.isnan(r["box_iou"]) and r["box_iou"] >= 0.50
        and not np.isnan(r["mask_dice"]) and r["mask_dice"] < 0.65
    )
    ds4_goodbox_lowdice_n = sum(
        1 for r in ds4_seg_enr
        if not np.isnan(r["box_iou"]) and r["box_iou"] >= 0.50
        and not np.isnan(r["mask_dice"]) and r["mask_dice"] < 0.65
    )
    ds4_hd60_n = sum(1 for r in ds4_seg_enr if not np.isnan(r["hd95_px"]) and r["hd95_px"] > 60.0)

    lines.extend([
        "### 2.3. Nhóm 3 — Ảnh Nhiễu Chuyển Động / Mờ Ranh giới (`Motion Artifact & Blurred Boundary`)\n",
        "**Cơ chế gây lỗi:** Chuyển động của bệnh nhân khi chụp MRI tạo hiệu ứng nhòe biên (motion blur) và bóng ma pha (phase-encoding ghosting). Trên dữ liệu khối u **Glioma** có ranh giới thâm nhiễm mờ, độ sắc nét gradient giảm khiến:\n",
        f"- Trên **`DS3 BRISC 2025`**, nhóm **Glioma** có tỷ lệ ca lỗi cao nhất (**`{ds3_gl_str}`**) so với Meningioma (`{ds3_me_str}`) và Pituitary (`{ds3_pi_str}`); toàn tập ghi nhận `{ds3_hd40_n}` lát cắt có `HD95 > 40 px` và `{ds3_goodbox_lowdice_n}` ca dù hộp đạt `Box IoU >= 0.50` nhưng `Mask Dice < 65%`.\n",
        f"- Trên **`DS4 BraTS2020`**, có **`{ds4_goodbox_lowdice_n}` lát cắt** đạt `Box IoU >= 0.50` nhưng `Mask Dice` vẫn tụt dưới `65%` và `{ds4_hd60_n}` lát có `HD95_1024 > 60 px` do đường biên phù não/thâm nhiễm mờ.\n",
        "---\n",
        "## 3. Hướng Phát triển Đề xuất: Bộ lọc Đối xứng Bán cầu (`Bilateral Symmetry Filtering`)\n",
        "Đã cài đặt mô-đun prototype hoàn chỉnh tại [symmetry_filter.py](../../../utils/symmetry_filter.py) với 4 bước xử lý:\n",
        "1. **Ước lượng trục đối xứng dọc (`estimate_midline_axis`):** Tìm tâm $x_0$ và góc nghiêng đầu $\\theta \\in [-6^\\circ, +6^\\circ]$ tối ưu sai số đối xứng trong vùng nhu mô não.\n",
        "2. **Tính bản đồ bất đối xứng (`compute_asymmetry_map`):** Căn thẳng trục giữa, lật ảnh $I_{\\text{flip}}(x, y) = I_{\\text{aligned}}(W - 1 - x, y)$, làm mịn Gaussian $\\sigma = 2.0$ và tính $A(x,y) = |I_{\\text{smooth}} - I_{\\text{flip}}|$ chuẩn hóa theo dải nhu mô.\n",
        "3. **Tái trọng số Saliency & Phát hiện FP đối xứng (`apply_bilateral_symmetry_filter`):** Phạt các vùng vừa có bất đối xứng mô học thấp vừa kích hoạt đối xứng hai bên (não thất bên, đám rối màng mạch, khe Sylvius), đồng thời áp dụng **`Midline Guard`** (`enable_midline_guard=True`) cho dải trung tâm yên bướm để tránh lọc nhầm khối u tuyến yên (Pituitary) vốn đối xứng tự nhiên qua trục $x = x_0$.\n",
        "4. **Giới hạn kỹ thuật cần lưu ý trong nghiên cứu tiếp theo:** Cần tắt/giảm hệ số phạt khi khối u dạng *butterfly glioma* đối xứng qua thể chai hoặc trên ảnh lát cắt nghiêng dọc (Sagittal — nơi trục ngang là trước-sau chứ không phải trái-phải).\n",
        "| Kịch bản kiểm nghiệm Prototype (`utils/symmetry_filter.py`) | Tương quan đối xứng toàn não | Bất đối xứng tại ROI | Suy giảm đỉnh saliency | Năng lượng giữ lại | Kết luận bộ lọc |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for d in demo:
        status = "Cảnh báo FP đối xứng (Dập tắt)" if d["is_bilateral_fp_suspect"] else ("Bảo vệ Midline Guard" if d["used_midline_guard"] else "Giữ khối u bất đối xứng")
        sc_lbl = d["scenario"].replace("\n", " ")
        lines.append(
            f"| {sc_lbl} | {d['global_symmetry_corr']:.3f} | {d['roi_mean_asymmetry']:.3f} | "
            f"**{d['peak_suppression_ratio']*100:.1f}%** | {d['saliency_energy_retained']*100:.1f}% | {status} |"
        )
    lines.append("\n![Demo Bilateral Symmetry Filtering](../../../image/tuan6/hai/fig3_bilateral_symmetry_concept_and_demo.png)\n")

    if online_extras and online_extras.get("has_fig4_real_grid"):
        lines.extend([
            "---\n",
            "## 4. Kết quả Kiểm định Bổ sung trên Ảnh MRI Thật (Google Colab)\n",
            f"- Đã quét trực tiếp **{online_extras['n_real_quality_checked']}** ảnh MRI thật (chỉ số `Laplacian`, `Tenengrad`, `Motion Ghosting Ratio`) và đánh giá **`Bilateral Symmetry Filtering`** trên **{online_extras['n_real_symmetry_checked']}** ảnh ca lỗi/FP thật thuộc 4 bộ dữ liệu (`DS1–DS4`).",
            "- Chi tiết xem tại [failure_real_mri_quality_metrics.csv](failure_real_mri_quality_metrics.csv) và [bilateral_symmetry_real_mri_eval.csv](bilateral_symmetry_real_mri_eval.csv).\n",
        ])
        q_tbl = online_extras.get("quality_table") or []
        if q_tbl:
            lines.extend([
                "| Bộ Dữ liệu | Nhóm mẫu ảnh thật | Số ảnh | `Laplacian Var` TB | `Ghosting Ratio` TB |",
                "|---|---|---:|---:|---:|",
            ])
            for qr in q_tbl:
                lines.append(
                    f"| `{qr['dataset']}` | `CONTROL_OK` vs `BOUNDARY_CANDIDATE` | {qr['n_ctrl']} vs {qr['n_bnd']} | "
                    f"`{qr['ctrl_lap']:.4f}` → **`{qr['bnd_lap']:.4f}`** | `{qr['ctrl_ghost']:.4f}` → `{qr['bnd_ghost']:.4f}` |"
                )
            lines.append("")
        fp_s = online_extras.get("fp_sym_stats")
        tum_s = online_extras.get("tumor_sym_stats")
        if fp_s and fp_s["n"] > 0:
            fp_rate = 100.0 * fp_s["n_flagged"] / max(fp_s["n"], 1)
            lines.append(
                f"- **Kết quả chạy thực tế `Bilateral Symmetry Filtering` trên `{online_extras['n_real_symmetry_checked']}` lát cắt thật:**\n"
                f"  - Trên **`{fp_s['n']}` ca `FP / No Tumor` thật:** độ suy giảm đỉnh kích hoạt trung bình đạt **`{fp_s['mean_peak_supp_pct']:.1f}%`** "
                f"(`roi_mean_asymmetry = {fp_s['mean_roi_asym']:.3f}`), bắt cờ loại **`{fp_s['n_flagged']} / {fp_s['n']}` (`{fp_rate:.1f}%`) ca FP đối xứng giả**."
            )
            if tum_s and tum_s["n"] > 0:
                lines.append(
                    f"  - Trên **`{tum_s['n']}` ca u sát não thất / đường giữa thật:** mức suy giảm đỉnh trung bình còn **`{tum_s['mean_peak_supp_pct']:.1f}%`**, "
                    f"**`{tum_s['n_midline_guard']} / {tum_s['n']}` ca** được `Midline Guard` tự động bảo vệ (`{tum_s['n_flagged']} / {tum_s['n']}` ca bị gắn cờ ở lát cắt nghiêng/đối xứng qua đường giữa)."
                )
            lines.append(
                "  - *Lưu ý hiệu chỉnh kỹ thuật:* Trên ảnh MRI thực tế đã tăng tương phản `CLAHE`, phương sai `Laplacian` nền nằm trong khoảng `0.05–0.51`, "
                "do đó ngưỡng nhận diện mờ/nhiễu tự động cần chuẩn hóa theo phân vị nội bộ từng bộ dữ liệu thay vì ngưỡng cứng."
            )
            lines.append("")
        lines.append("![Lưới ảnh MRI thật 3 nhóm Failure Case](../../../image/tuan6/hai/fig4_real_mri_failure_grid_3categories.png)\n")

    lines.extend([
        "---\n",
        "## Tài nguyên & Lệnh Tái lập\n",
        "- **Mã nguồn phân tích & Prototype:** [analyze_week6_failure_hai.py](../../../eval/analyze_week6_failure_hai.py), [symmetry_filter.py](../../../utils/symmetry_filter.py)\n",
        "- **Unit tests:** [test_week6_hai_failure_symmetry.py](../../../tests/test_week6_hai_failure_symmetry.py)\n",
        "- **Notebook Colab (tùy chọn quét ảnh MRI thật):** [Week6_FailureCase_4Datasets_BilateralSymmetry_Hai_Colab.ipynb](../../../notebooks/Week6_FailureCase_4Datasets_BilateralSymmetry_Hai_Colab.ipynb)\n",
        "- **Bảng CSV/JSON:** [failure_4datasets_taxonomy.csv](failure_4datasets_taxonomy.csv), [failure_tumor_size_stratification.csv](failure_tumor_size_stratification.csv), [failure_spatial_midline_analysis.csv](failure_spatial_midline_analysis.csv), [failure_top_cases_by_category.csv](failure_top_cases_by_category.csv), [week6_failure_summary.json](week6_failure_summary.json)\n",
        "```bash\n",
        "python -m unittest tests.test_week6_hai_failure_symmetry -v\n",
        "python -m eval.analyze_week6_failure_hai\n",
        "```\n",
    ])
    text = "\n".join(lines)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_md = report_path.with_suffix(".md.tmp")
    tmp_md.write_text(text, encoding="utf-8")
    tmp_md.replace(report_path)
    return text


def run_analysis(
    repo_root: Path,
    out_dir: Path | None = None,
    fig_dir: Path | None = None,
    with_images: bool = False,
) -> dict[str, Any]:
    """Chạy trọn bộ phân tích Failure Cases Tuần 6 và xuất báo cáo/biểu đồ."""
    out_p = out_dir or (repo_root / "reports/tuan6/hai")
    fig_p = fig_dir or (repo_root / "image/tuan6/hai")
    out_p.mkdir(parents=True, exist_ok=True)
    fig_p.mkdir(parents=True, exist_ok=True)

    raw_records = load_unified_samples(repo_root)
    enriched = [classify_failure_record(r) for r in raw_records]
    tables = compute_tables(enriched, repo_root)

    _save_csv(out_p / "failure_4datasets_taxonomy.csv", tables["taxonomy_rows"])
    _save_csv(out_p / "failure_tumor_size_stratification.csv", tables["size_rows"])
    _save_csv(out_p / "failure_spatial_midline_analysis.csv", tables["spatial_rows"])
    _save_csv(out_p / "failure_top_cases_by_category.csv", tables["top_cases"])

    offline_extras = plot_offline_figures(enriched, tables, fig_p)
    if with_images:
        online_extras = run_real_mri_colab_audit(repo_root, enriched, tables, out_p, fig_p)
        reloaded = _load_existing_real_mri_extras(out_p, fig_p)
        if reloaded is not None:
            online_extras = reloaded
    else:
        online_extras = _load_existing_real_mri_extras(out_p, fig_p)

    summary_online = (
        {
            "n_real_quality_checked": online_extras["n_real_quality_checked"],
            "n_real_symmetry_checked": online_extras["n_real_symmetry_checked"],
            "has_fig4_real_grid": online_extras["has_fig4_real_grid"],
        }
        if online_extras
        else {"ran_with_images": False}
    )
    summary = {
        "total_samples_audited": len(enriched),
        "dataset_taxonomy": tables["taxonomy_rows"],
        "fp_notumor_breakdown": tables["fp_summary"],
        "bilateral_symmetry_prototype_demo": offline_extras["demo_symmetry_stats"],
        "real_mri_colab_audit": summary_online,
        "recommended_future_work": "Bilateral Symmetry Filtering (utils/symmetry_filter.py) kết hợp Midline Guard bảo vệ vùng tuyến yên.",
    }
    sum_path = out_p / "week6_failure_summary.json"
    tmp_json = sum_path.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_json.replace(sum_path)
    build_markdown_report(tables, offline_extras, online_extras, out_p / "BAO_CAO_TUAN6_HAI.md", enriched=enriched)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", default=".", help="Thư mục gốc repository BrainTumorDetect")
    ap.add_argument("--out-dir", default="reports/tuan6/hai", help="Thư mục xuất CSV/JSON/Markdown")
    ap.add_argument("--fig-dir", default="image/tuan6/hai", help="Thư mục xuất biểu đồ PNG")
    ap.add_argument("--with-images", action="store_true", help="Quét thêm ảnh MRI thật trên Colab để đo nhiễu chuyển động & test Bilateral Symmetry Filtering")
    args = ap.parse_args(argv)

    repo = Path(args.repo_root).resolve()
    summary = run_analysis(
        repo_root=repo,
        out_dir=(repo / args.out_dir),
        fig_dir=(repo / args.fig_dir),
        with_images=args.with_images,
    )
    print(f"[Week 6 Hai] Audited {summary['total_samples_audited']} samples across {len(summary['dataset_taxonomy'])} datasets.")


if __name__ == "__main__":
    main()
