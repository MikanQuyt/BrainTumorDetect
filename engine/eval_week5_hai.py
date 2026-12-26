"""Kiểm thử End-to-End trên tập Test BRISC 2025 & False Positive Test trên ảnh No Tumor (DS2 Indk214 + BRISC 2025) — Tuần 5 (Nguyễn Thanh Hải).

Ví dụ sử dụng trên Google Colab:
    python -m engine.eval_week5_hai \
        --vit-ckpt /content/drive/MyDrive/ProjectAI/Hai/multiclass/loss_best.pth \
        --medsam-ckpt /content/BrainTumorDetect/checkpoints/medsam_vit_b.pth \
        --medsam-lora-ckpt /content/drive/MyDrive/BrainTumorDetect_Week4_Hai/medsam_lora_brisc2025_r8_box/best_medsam_lora.pt \
        --ds3-ann dataset/ds3_annotations.json \
        --ds2-ann dataset/ds2_annotations.json \
        --out /content/drive/MyDrive/BrainTumorDetect_Week5_Hai
"""
from __future__ import annotations

import argparse
import csv
import heapq
import json
import os
from pathlib import Path
import sys
from typing import Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from data.skull_crop import binarize_mask, mask_to_box, read_image  # noqa: E402
from engine._common import save_json_atomic, validate_device  # noqa: E402
from engine.infer_pipeline import save_pipeline_visual  # noqa: E402
from models.cascaded_pipeline import BrainTumorCascadedPipeline, PipelineConfig  # noqa: E402
from utils.metrics import (  # noqa: E402
    ClassificationMeter,
    SegmentationMeter,
    box_iou_score,
    detection_metrics,
)
from utils.postprocess import PostProcessConfig  # noqa: E402

CLASS_NAMES = ["no_tumor", "glioma", "meningioma", "pituitary"]
TUMOR_CLASSES = ("glioma", "meningioma", "pituitary")
DEFAULT_THRESHOLDS = (0.35, 0.50, 0.65, 0.80)


def _save_json(path: Path, obj: dict | list) -> None:
    save_json_atomic(path, obj)


def _save_csv(path: Path, rows: list[dict], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = list(fieldnames) if fieldnames is not None else list(rows[0].keys())
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def _scale_gt_box_to_orig(gt_box: Sequence[float] | None, gt_mask: np.ndarray | None = None) -> np.ndarray | None:
    if gt_box is not None and len(gt_box) == 4:
        return np.asarray(gt_box, dtype=np.float32)
    if gt_mask is not None and gt_mask.any():
        derived = mask_to_box(gt_mask)
        if derived is not None:
            return np.asarray(derived, dtype=np.float32)
    return None


def load_records(
    ann_path: Path,
    root: Path,
    split: str | None = "test",
    only_no_tumor: bool = False,
    limit: int = 0,
    seed: int = 42,
) -> list[dict]:
    """Đọc danh sách mẫu từ file JSON annotation, lọc theo split/nhãn và nạp sẵn đường dẫn tuyệt đối."""
    raw = json.loads(ann_path.read_text(encoding="utf-8-sig"))
    out = []
    for r in raw:
        if split is not None and str(r.get("split", "")) != split:
            continue
        has_tumor = int(r.get("has_tumor", 0))
        sub_lbl = int(r.get("sub_class_label", 0))
        if only_no_tumor and (has_tumor != 0 or sub_lbl != 0):
            continue
        ip = Path(r["img_path"])
        if not ip.is_absolute():
            ip = root / ip
        mp = None
        if r.get("has_mask") and r.get("mask_path"):
            mp_cand = Path(r["mask_path"])
            mp = mp_cand if mp_cand.is_absolute() else (root / mp_cand)
        out.append({
            **r,
            "abs_img_path": ip,
            "abs_mask_path": mp,
            "has_tumor": has_tumor,
            "sub_class_label": sub_lbl,
        })
    if limit > 0 and len(out) > limit:
        rng = np.random.RandomState(seed)
        if only_no_tumor:
            keep = sorted(rng.choice(len(out), limit, replace=False))
            out = [out[i] for i in keep]
        else:
            # Stratified subsampling preserves class mix when --e2e-limit < dataset size.
            by_cls: dict[int, list[int]] = {}
            for idx_r, rec in enumerate(out):
                by_cls.setdefault(int(rec["sub_class_label"]), []).append(idx_r)
            selected: list[int] = []
            remaining = limit
            classes = sorted(by_cls.keys())
            for ci, c in enumerate(classes):
                pool = by_cls[c]
                if ci == len(classes) - 1:
                    quota = min(len(pool), remaining)
                else:
                    quota = min(len(pool), max(1, int(round(limit * len(pool) / len(out)))))
                    quota = min(quota, max(remaining - (len(classes) - 1 - ci), 0))
                if quota > 0:
                    picks = rng.choice(pool, quota, replace=False).tolist()
                    selected.extend(picks)
                    remaining -= quota
            if remaining > 0:
                leftover = sorted(set(range(len(out))) - set(selected))
                selected.extend(rng.choice(leftover, min(remaining, len(leftover)), replace=False).tolist())
            out = [out[i] for i in sorted(selected)]
    return out


def _read_rgb_and_mask(rec: dict) -> tuple[np.ndarray, np.ndarray | None]:
    bgr = read_image(rec["abs_img_path"], cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Không đọc được ảnh MRI: {rec['abs_img_path']}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gt_mask = None
    if rec.get("abs_mask_path") is not None:
        raw_m = read_image(rec["abs_mask_path"], cv2.IMREAD_GRAYSCALE)
        if raw_m is not None:
            gt_mask = binarize_mask(raw_m) > 0
            if gt_mask.shape != rgb.shape[:2]:
                gt_mask = cv2.resize(gt_mask.astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return rgb, gt_mask


def evaluate_end_to_end(
    pipeline: BrainTumorCascadedPipeline,
    records: list[dict],
    prompt_modes: Sequence[str] = ("hybrid", "box"),
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    save_visuals_dir: Path | None = None,
) -> dict:
    """Đánh giá End-to-End trên toàn bộ tập Test BRISC 2025 (cả No Tumor lẫn Glioma/Meningioma/Pituitary).

    Tận dụng `ImageEmbeddingCache` để đánh giá đồng thời nhiều `prompt_mode` (`hybrid` & `box`)
    chỉ với 1 lượt chạy MedSAM Image Encoder cho mỗi lát cắt có u.
    """
    if not records:
        raise ValueError("Danh sách mẫu đánh giá End-to-End rỗng.")

    pipeline.clear_cache()
    cls_meter = ClassificationMeter(class_names=CLASS_NAMES)
    det_probs: list[float] = []
    det_y_true: list[int] = []

    all_seg_raw: dict[str, SegmentationMeter] = {m: SegmentationMeter() for m in prompt_modes}
    all_seg_post: dict[str, SegmentationMeter] = {m: SegmentationMeter() for m in prompt_modes}
    tp_seg_raw: dict[str, SegmentationMeter] = {m: SegmentationMeter() for m in prompt_modes}
    tp_seg_post: dict[str, SegmentationMeter] = {m: SegmentationMeter() for m in prompt_modes}
    cls_seg_all: dict[str, dict[str, SegmentationMeter]] = {
        m: {c: SegmentationMeter() for c in TUMOR_CLASSES} for m in prompt_modes
    }
    cls_seg_tp: dict[str, dict[str, SegmentationMeter]] = {
        m: {c: SegmentationMeter() for c in TUMOR_CLASSES} for m in prompt_modes
    }

    box_ious_all: dict[str, list[float]] = {m: [] for m in prompt_modes}
    box_ious_tp: dict[str, list[float]] = {m: [] for m in prompt_modes}
    pt_hits_tp: dict[str, list[bool]] = {m: [] for m in prompt_modes}

    lat_by_mode: dict[str, list[dict[str, float]]] = {m: [] for m in prompt_modes}
    per_sample_rows: list[dict] = []
    saved_classes: set[str] = set()

    primary_mode = prompt_modes[0]
    for idx, rec in enumerate(records):
        rgb, gt_mask = _read_rgb_and_mask(rec)
        y_cls = int(rec["sub_class_label"])
        has_tumor_gt = int(rec["has_tumor"])
        cname = CLASS_NAMES[y_cls] if 0 <= y_cls < len(CLASS_NAMES) else f"class_{y_cls}"
        gt_box = _scale_gt_box_to_orig(rec.get("gt_box"), gt_mask=gt_mask)
        img_key = f"brisc_e2e_{idx}_{Path(rec['img_path']).name}"

        cls_recorded = False
        for mode_idx, pmode in enumerate(prompt_modes):
            res = pipeline.predict(
                rgb,
                input_color="rgb",
                image_key=img_key,
                prompt_mode=pmode,
                bypass_cache=False,
                return_cropped=(save_visuals_dir is not None and cname not in saved_classes),
            )
            lat_by_mode[pmode].append({**res.timing_breakdown(), "early_exit": float(res.early_exit), "cache_hit": float(res.cache_hit)})

            if not cls_recorded:
                cls_meter.update([y_cls], [res.class_probs])
                det_y_true.append(has_tumor_gt)
                det_probs.append(float(res.tumor_prob))
                cls_recorded = True

            if save_visuals_dir is not None and pmode == primary_mode and cname not in saved_classes:
                save_pipeline_visual(
                    rgb,
                    res,
                    save_visuals_dir / f"e2e_{cname}.png",
                    gt_mask=gt_mask,
                    title_prefix=f"BRISC Test ({cname}) — ",
                )
                saved_classes.add(cname)

            # Đánh giá phân vùng & hộp định vị trên các lát có nhãn mask & có u (719 mẫu)
            if has_tumor_gt == 1 and gt_mask is not None and gt_mask.any():
                if res.early_exit:
                    # Bị bỏ sót ở Stage 1 -> Dice = 0, IoU = 0, Box IoU = 0 trong đánh giá End-to-End toàn tập
                    all_seg_raw[pmode].add_precomputed(0.0, 0.0, pred_empty=True, gt_empty=False)
                    all_seg_post[pmode].add_precomputed(0.0, 0.0, pred_empty=True, gt_empty=False)
                    if cname in cls_seg_all[pmode]:
                        cls_seg_all[pmode][cname].add_precomputed(0.0, 0.0, pred_empty=True, gt_empty=False)
                    box_ious_all[pmode].append(0.0)
                    raw_d = post_d = raw_i = post_i = 0.0
                    raw_h = post_h = float("nan")
                    biou = 0.0
                    pt_in_mask = False
                else:
                    raw_m = res.raw_mask_orig
                    post_m = res.final_mask_orig
                    r_raw = all_seg_raw[pmode].update(raw_m, gt_mask)
                    r_post = all_seg_post[pmode].update(post_m, gt_mask)
                    tp_seg_raw[pmode].add_precomputed(
                        r_raw["dice"], r_raw["iou"], hd95_val=r_raw["hd95"],
                        pred_empty=r_raw["pred_empty"], gt_empty=r_raw["gt_empty"],
                    )
                    tp_seg_post[pmode].add_precomputed(
                        r_post["dice"], r_post["iou"], hd95_val=r_post["hd95"],
                        pred_empty=r_post["pred_empty"], gt_empty=r_post["gt_empty"],
                    )
                    if cname in cls_seg_all[pmode]:
                        cls_seg_all[pmode][cname].add_precomputed(
                            r_post["dice"], r_post["iou"], hd95_val=r_post["hd95"],
                            pred_empty=r_post["pred_empty"], gt_empty=r_post["gt_empty"],
                        )
                        cls_seg_tp[pmode][cname].add_precomputed(
                            r_post["dice"], r_post["iou"], hd95_val=r_post["hd95"],
                            pred_empty=r_post["pred_empty"], gt_empty=r_post["gt_empty"],
                        )

                    biou = float(box_iou_score(res.box_orig, gt_box)) if (res.box_orig is not None and gt_box is not None) else 0.0
                    box_ious_all[pmode].append(biou)
                    box_ious_tp[pmode].append(biou)

                    pt_in_mask = False
                    primary_pt = res.primary_point_orig()
                    if primary_pt is not None:
                        px, py = primary_pt
                        ih, iw = gt_mask.shape
                        ix = int(np.clip(round(px), 0, iw - 1))
                        iy = int(np.clip(round(py), 0, ih - 1))
                        pt_in_mask = bool(gt_mask[iy, ix])
                        pt_hits_tp[pmode].append(pt_in_mask)

                    raw_d, post_d = r_raw["dice"], r_post["dice"]
                    raw_i, post_i = r_raw["iou"], r_post["iou"]
                    raw_h, post_h = r_raw["hd95"], r_post["hd95"]

                per_sample_rows.append({
                    "idx": idx,
                    "file": Path(rec["img_path"]).name,
                    "prompt_mode": pmode,
                    "true_class": cname,
                    "has_tumor_gt": has_tumor_gt,
                    "tumor_prob": round(float(res.tumor_prob), 6),
                    "pred_class": res.pred_label,
                    "early_exit": bool(res.early_exit),
                    "box_iou": round(biou, 5),
                    "peak_in_gt": pt_in_mask,
                    "raw_dice": round(float(raw_d), 5),
                    "post_dice": round(float(post_d), 5),
                    "raw_iou": round(float(raw_i), 5),
                    "post_iou": round(float(post_i), 5),
                    "raw_hd95": round(float(raw_h), 3) if not np.isnan(raw_h) else "",
                    "post_hd95": round(float(post_h), 3) if not np.isnan(post_h) else "",
                    "total_ms": round(res.timing_ms("total"), 3),
                })
            elif pmode == primary_mode:
                # Lát cắt No Tumor (181 mẫu): ghi nhận False Positive nếu không early_exit
                per_sample_rows.append({
                    "idx": idx,
                    "file": Path(rec["img_path"]).name,
                    "prompt_mode": pmode,
                    "true_class": cname,
                    "has_tumor_gt": has_tumor_gt,
                    "tumor_prob": round(float(res.tumor_prob), 6),
                    "pred_class": res.pred_label,
                    "early_exit": bool(res.early_exit),
                    "box_iou": "",
                    "peak_in_gt": "",
                    "raw_dice": "",
                    "post_dice": "",
                    "raw_iou": "",
                    "post_iou": "",
                    "raw_hd95": "",
                    "post_hd95": "",
                    "total_ms": round(res.timing_ms("total"), 3),
                })

        if (idx + 1) % 150 == 0 or (idx + 1) == len(records):
            print(f"  [BRISC E2E] Đã kiểm thử {idx + 1}/{len(records)} mẫu...", flush=True)

    # Tổng hợp chỉ số phân loại + ngưỡng sàng lọc
    cls_summary = cls_meter.compute(with_detection=False)
    y_true_arr = np.asarray(det_y_true, dtype=np.int64)
    y_prob_arr = np.asarray(det_probs, dtype=np.float64)
    threshold_sweep = [
        detection_metrics(y_true_arr, y_prob_arr, threshold=float(t))
        for t in thresholds
    ]
    active_det = detection_metrics(y_true_arr, y_prob_arr, threshold=pipeline.detection_threshold)

    # Tổng hợp theo từng prompt_mode
    seg_by_mode = {}
    for pmode in prompt_modes:
        biou_all = np.asarray(box_ious_all[pmode], dtype=float)
        biou_tp = np.asarray(box_ious_tp[pmode], dtype=float)
        lat_rows = lat_by_mode[pmode]
        all_totals = [r["total"] for r in lat_rows]
        tumor_rows_lat = [r for r in lat_rows if r["early_exit"] == 0.0]
        tumor_totals = [r["total"] for r in tumor_rows_lat]
        tumor_cold_totals = [r["total"] for r in tumor_rows_lat if r["cache_hit"] == 0.0]
        tumor_cached_totals = [r["total"] for r in tumor_rows_lat if r["cache_hit"] == 1.0]
        ee_totals = [r["total"] for r in lat_rows if r["early_exit"] == 1.0]
        cache_hit_rate = (
            float(len(tumor_cached_totals) / len(tumor_rows_lat)) if tumor_rows_lat else 0.0
        )

        per_cls_out = {}
        for c in TUMOR_CLASSES:
            m_all = cls_seg_all[pmode][c]
            m_tp = cls_seg_tp[pmode][c]
            per_cls_out[c] = {
                "n_total": len(m_all.rows),
                "n_detected_tp": len(m_tp.rows),
                "all_slices": m_all.summary() if m_all.rows else {},
                "detected_tp": m_tp.summary() if m_tp.rows else {},
            }

        seg_by_mode[pmode] = {
            "all_tumor_slices": {
                "raw": all_seg_raw[pmode].summary() if all_seg_raw[pmode].rows else {},
                "postprocess": all_seg_post[pmode].summary() if all_seg_post[pmode].rows else {},
            },
            "detected_tp_slices": {
                "raw": tp_seg_raw[pmode].summary() if tp_seg_raw[pmode].rows else {},
                "postprocess": tp_seg_post[pmode].summary() if tp_seg_post[pmode].rows else {},
            },
            "per_class": per_cls_out,
            "localization": {
                "n_all": int(biou_all.size),
                "mean_box_iou_all": float(biou_all.mean()) if biou_all.size else 0.0,
                "n_tp": int(biou_tp.size),
                "mean_box_iou_tp": float(biou_tp.mean()) if biou_tp.size else 0.0,
                "median_box_iou_tp": float(np.median(biou_tp)) if biou_tp.size else 0.0,
                "iou_at_50_tp": float((biou_tp >= 0.50).mean()) if biou_tp.size else 0.0,
                "iou_at_75_tp": float((biou_tp >= 0.75).mean()) if biou_tp.size else 0.0,
                "pointing_game_acc_tp": float(np.mean(pt_hits_tp[pmode])) if pt_hits_tp[pmode] else None,
            },
            "latency_ms": {
                "mean_all": round(float(np.mean(all_totals)), 3) if all_totals else 0.0,
                "fps_all": round(1000.0 / max(float(np.mean(all_totals)), 1e-6), 2) if all_totals else 0.0,
                "mean_tumor": round(float(np.mean(tumor_totals)), 3) if tumor_totals else 0.0,
                "mean_tumor_cold": round(float(np.mean(tumor_cold_totals)), 3) if tumor_cold_totals else None,
                "mean_tumor_cached": round(float(np.mean(tumor_cached_totals)), 3) if tumor_cached_totals else None,
                "cache_hit_rate_tumor": round(cache_hit_rate, 4),
                "mean_early_exit": round(float(np.mean(ee_totals)), 3) if ee_totals else 0.0,
                "stage_means": {
                    k: round(float(np.mean([r[k] for r in lat_rows])), 3)
                    for k in ("preprocess", "stage1_classify", "prompt_gen", "stage2_encode", "stage2_decode", "postprocess", "total")
                } if lat_rows else {},
            },
        }

    return {
        "n_total": len(records),
        "n_tumor": int((y_true_arr == 1).sum()),
        "n_no_tumor": int((y_true_arr == 0).sum()),
        "detection_threshold": pipeline.detection_threshold,
        "classification": cls_summary,
        "detection_active": active_det,
        "detection_threshold_sweep": threshold_sweep,
        "segmentation_by_prompt_mode": seg_by_mode,
        "per_sample_rows": per_sample_rows,
    }


def evaluate_false_positives(
    pipeline: BrainTumorCascadedPipeline,
    records: list[dict],
    dataset_label: str,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    prompt_mode: str = "hybrid",
    no_gate_limit: int = 50,
    save_fp_visuals_dir: Path | None = None,
    max_fp_visuals: int = 8,
    seed: int = 42,
) -> dict:
    """Kiểm thử False Positive trên tập ảnh No Tumor (không có u).

    Đo đạc:
      1. Khi bật ngắt sớm (`Early Exit`) qua các ngưỡng τ ∈ {0.35, 0.50, 0.65, 0.80}:
         - Tỷ lệ báo động giả `FPR (%)`, `Specificity (%)`, số ca sinh mask giả (`> 0 px`),
           diện tích mask giả trung bình trước/sau hậu xử lý hình thái học.
      2. Đối chứng khi TẮT ngắt sớm (`No Gate`, ép chạy MedSAM trên tối đa `no_gate_limit` ảnh lành)
         để chứng minh vai trò chặn False Positive của Stage 1 Early Exit.
    """
    if not records:
        raise ValueError(f"Danh sách mẫu No Tumor cho {dataset_label} rỗng.")

    min_tau = float(min(thresholds))
    sample_records: list[dict] = []
    keep_visuals = save_fp_visuals_dir is not None and max_fp_visuals > 0
    # Bounded min-heap retains only the top `max_fp_visuals` FP samples in memory.
    fp_heap: list[tuple[float, int, np.ndarray, object, str]] = []

    # Chạy 1 lượt ở ngưỡng min(thresholds) để vừa lấy P(Tumor) mọi ảnh, vừa chạy Stage 2 cho các ca nghi ngờ FP
    with pipeline.runtime_options(detection_threshold=min_tau):
        for idx, rec in enumerate(records):
            rgb, _ = _read_rgb_and_mask(rec)
            img_area = int(rgb.shape[0] * rgb.shape[1])
            img_key = f"fp_{dataset_label}_{idx}_{Path(rec['img_path']).name}"
            res = pipeline.predict(
                rgb,
                input_color="rgb",
                image_key=img_key,
                prompt_mode=prompt_mode,
                bypass_cache=True,
                return_cropped=keep_visuals,
            )
            raw_px = res.raw_mask_pixels()
            post_px = res.final_mask_pixels()
            sample_records.append({
                "dataset": dataset_label,
                "idx": idx,
                "file": Path(rec["img_path"]).name,
                "orig_split": str(rec.get("orig_split", "")),
                "split": str(rec.get("split", "")),
                "tumor_prob": round(float(res.tumor_prob), 6),
                "pred_class": res.pred_label,
                "raw_mask_px": raw_px,
                "post_mask_px": post_px,
                "post_mask_area_pct": round(100.0 * post_px / max(img_area, 1), 4),
                "total_ms": round(res.timing_ms("total"), 3),
            })
            if keep_visuals and res.tumor_prob >= min_tau:
                entry = (float(res.tumor_prob), idx, rgb, res, Path(rec["img_path"]).name)
                if len(fp_heap) < max_fp_visuals:
                    heapq.heappush(fp_heap, entry)
                elif entry[0] > fp_heap[0][0]:
                    heapq.heapreplace(fp_heap, entry)

            if (idx + 1) % 250 == 0 or (idx + 1) == len(records):
                print(f"  [FP Test: {dataset_label}] Đã kiểm tra {idx + 1}/{len(records)} ảnh No Tumor...", flush=True)

    # Lưu ảnh trực quan các ca False Positive có xác suất tumor_prob cao nhất
    if keep_visuals and fp_heap:
        top_fps = sorted(fp_heap, key=lambda x: x[0], reverse=True)
        for rank, (_prob, _idx, rgb_fp, res_fp, fname) in enumerate(top_fps):
            save_pipeline_visual(
                rgb_fp,
                res_fp,
                save_fp_visuals_dir / f"fp_{dataset_label}_top{rank + 1}_{Path(fname).stem}.png",
                gt_mask=None,
                title_prefix=f"[{dataset_label} FP #{rank + 1}] {fname} — ",
            )

    # Tổng hợp bảng quét ngưỡng τ ∈ {0.35, 0.50, 0.65, 0.80}
    n_total = len(sample_records)
    sweep_rows = []
    for tau in thresholds:
        tau_f = float(tau)
        fp_sub = [r for r in sample_records if r["tumor_prob"] >= tau_f]
        tn_cnt = n_total - len(fp_sub)
        fp_cnt = len(fp_sub)
        fp_nonempty_raw = sum(1 for r in fp_sub if r["raw_mask_px"] > 0)
        fp_nonempty_post = sum(1 for r in fp_sub if r["post_mask_px"] > 0)
        mean_raw_px = float(np.mean([r["raw_mask_px"] for r in fp_sub])) if fp_sub else 0.0
        mean_post_px = float(np.mean([r["post_mask_px"] for r in fp_sub])) if fp_sub else 0.0
        mean_area_pct = float(np.mean([r["post_mask_area_pct"] for r in fp_sub])) if fp_sub else 0.0
        # Nếu tumor_prob < tau, Early Exit xảy ra ngay sau Stage 1 nên chi phí ~ chi phí trung bình của các ca early exit
        ee_lats = [r["total_ms"] for r in sample_records if r["tumor_prob"] < min_tau]
        avg_ee_ms = float(np.mean(ee_lats)) if ee_lats else float(np.mean([r["total_ms"] for r in sample_records]))
        est_lats = [r["total_ms"] if r["tumor_prob"] >= tau_f else avg_ee_ms for r in sample_records]

        sweep_rows.append({
            "dataset": dataset_label,
            "threshold": tau_f,
            "n_no_tumor": n_total,
            "tn_early_exit": tn_cnt,
            "specificity_pct": round(100.0 * tn_cnt / max(n_total, 1), 2),
            "fp_stage1_count": fp_cnt,
            "fpr_stage1_pct": round(100.0 * fp_cnt / max(n_total, 1), 2),
            "fp_nonempty_raw": fp_nonempty_raw,
            "fp_nonempty_post": fp_nonempty_post,
            "fp_raw_mean_px": round(mean_raw_px, 1),
            "fp_post_mean_px": round(mean_post_px, 1),
            "fp_post_mean_area_pct": round(mean_area_pct, 3),
            "mean_latency_ms": round(float(np.mean(est_lats)), 2),
        })

    # Đối chứng tắt Early Exit (No Gate: τ = 0.0) trên tối đa `no_gate_limit` ảnh No Tumor
    no_gate_summary = None
    if no_gate_limit > 0:
        if len(records) > no_gate_limit:
            rng = np.random.RandomState(seed)
            keep_ng = sorted(rng.choice(len(records), no_gate_limit, replace=False))
            sub_ng = [records[i] for i in keep_ng]
        else:
            sub_ng = list(records)
        ng_raw_px, ng_post_px, ng_area_pct, ng_lats = [], [], [], []
        with pipeline.runtime_options(detection_threshold=0.0):
            for idx, rec in enumerate(sub_ng):
                rgb, _ = _read_rgb_and_mask(rec)
                img_area = int(rgb.shape[0] * rgb.shape[1])
                res_ng = pipeline.predict(
                    rgb,
                    input_color="rgb",
                    image_key=f"nogate_{dataset_label}_{idx}",
                    prompt_mode=prompt_mode,
                    bypass_cache=True,
                )
                ng_raw_px.append(res_ng.raw_mask_pixels())
                ppx = res_ng.final_mask_pixels()
                ng_post_px.append(ppx)
                ng_area_pct.append(100.0 * ppx / max(img_area, 1))
                ng_lats.append(res_ng.timing_ms("total"))
        n_ng = len(sub_ng)
        n_nonempty_ng = sum(1 for px in ng_post_px if px > 0)
        no_gate_summary = {
            "dataset": dataset_label,
            "n_tested": n_ng,
            "fp_nonempty_post": n_nonempty_ng,
            "fpr_no_gate_pct": round(100.0 * n_nonempty_ng / max(n_ng, 1), 2),
            "raw_mean_px": round(float(np.mean(ng_raw_px)), 1) if ng_raw_px else 0.0,
            "post_mean_px": round(float(np.mean(ng_post_px)), 1) if ng_post_px else 0.0,
            "post_mean_area_pct": round(float(np.mean(ng_area_pct)), 3) if ng_area_pct else 0.0,
            "mean_latency_ms": round(float(np.mean(ng_lats)), 2) if ng_lats else 0.0,
        }

    return {
        "dataset": dataset_label,
        "n_total": len(sample_records),
        "threshold_sweep": sweep_rows,
        "no_gate_baseline": no_gate_summary,
        "per_sample_rows": sample_records,
    }


def _plot_week5_figures(e2e_res: dict | None, fp_results: list[dict], img_dir: Path) -> list[str]:
    img_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    if e2e_res is not None:
        seg_modes = e2e_res["segmentation_by_prompt_mode"]
        modes = [m for m in ("hybrid", "box") if m in seg_modes] or list(seg_modes.keys())

        # Fig 1: Tổng quan End-to-End (All vs TP-only; Raw vs Postprocess; Hybrid vs Box)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
        x = np.arange(len(modes))
        w = 0.25
        all_raw = [seg_modes[m]["all_tumor_slices"]["raw"].get("dice", {}).get("mean", 0.0) * 100 for m in modes]
        all_post = [seg_modes[m]["all_tumor_slices"]["postprocess"].get("dice", {}).get("mean", 0.0) * 100 for m in modes]
        tp_post = [seg_modes[m]["detected_tp_slices"]["postprocess"].get("dice", {}).get("mean", 0.0) * 100 for m in modes]
        all_raw = [0.0 if np.isnan(v) else v for v in all_raw]
        all_post = [0.0 if np.isnan(v) else v for v in all_post]
        tp_post = [0.0 if np.isnan(v) else v for v in tp_post]

        b1 = axes[0].bar(x - w, all_raw, w, label="E2E All Tumor (Raw)", color="#60A5FA")
        b2 = axes[0].bar(x, all_post, w, label="E2E All Tumor (Postprocess)", color="#2563EB")
        b3 = axes[0].bar(x + w, tp_post, w, label="E2E Detected TP (Postprocess)", color="#0D9488")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f"Prompt: {m.upper()}" for m in modes], fontsize=10.5)
        axes[0].set_ylabel("Dice Score (%)")
        vals_bar = all_raw + all_post + tp_post
        axes[0].set_ylim(max(0.0, (min(vals_bar) if vals_bar else 0.0) - 10.0), 100.0)
        axes[0].set_title(f"End-to-End Dice trên BRISC 2025 Test (n={e2e_res['n_tumor']} có u)")
        axes[0].grid(axis="y", alpha=0.3)
        axes[0].legend(fontsize=8.5)
        for bars in (b1, b2, b3):
            for bar in bars:
                axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f"{bar.get_height():.2f}%",
                             ha="center", va="bottom", fontsize=8.5)

        # Panel 2: Ma trận nhầm lẫn phân loại đa lớp (900 mẫu)
        cm = np.asarray(e2e_res["classification"]["confusion_matrix"], dtype=int)
        im = axes[1].imshow(cm, cmap="Blues")
        axes[1].set_xticks(range(len(CLASS_NAMES)))
        axes[1].set_yticks(range(len(CLASS_NAMES)))
        axes[1].set_xticklabels([c.replace("_", " ").title() for c in CLASS_NAMES], rotation=20, fontsize=9)
        axes[1].set_yticklabels([c.replace("_", " ").title() for c in CLASS_NAMES], fontsize=9)
        axes[1].set_xlabel("Dự đoán (Stage 1 ViT-LoRA)")
        axes[1].set_ylabel("Nhãn thật")
        axes[1].set_title(f"Confusion Matrix (n={e2e_res['n_total']} | Acc={e2e_res['classification']['accuracy']*100:.2f}%)")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                col = "white" if cm[i, j] > cm.max() * 0.5 else "black"
                axes[1].text(j, i, str(cm[i, j]), ha="center", va="center", color=col, fontweight="bold")
        fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        plt.tight_layout()
        p1 = img_dir / "fig1_e2e_brisc2025_overview.png"
        plt.savefig(p1, dpi=180, bbox_inches="tight")
        plt.close(fig)
        generated.append(str(p1))

        # Fig 2: End-to-End Per-class (Glioma, Meningioma, Pituitary)
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
        cx = np.arange(len(TUMOR_CLASSES))
        cw = 0.34 if len(modes) == 2 else 0.5
        for mi, m in enumerate(modes):
            offset = (mi - (len(modes) - 1) / 2.0) * cw
            dices_c = [seg_modes[m]["per_class"][c]["all_slices"].get("dice", {}).get("mean", 0.0) * 100 for c in TUMOR_CLASSES]
            hd95_c = [seg_modes[m]["per_class"][c]["detected_tp"].get("hd95", {}).get("mean", 0.0) for c in TUMOR_CLASSES]
            hd95_c = [0.0 if np.isnan(v) else v for v in hd95_c]
            col = "#E11D48" if m == "hybrid" else "#2563EB"
            bars_d = axes[0].bar(cx + offset, dices_c, cw, label=f"E2E {m.upper()}", color=col)
            bars_h = axes[1].bar(cx + offset, hd95_c, cw, label=f"E2E {m.upper()}", color=col)
            for b in bars_d:
                axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.5)
            for b in bars_h:
                axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.5)

        axes[0].set_xticks(cx); axes[0].set_xticklabels([c.capitalize() for c in TUMOR_CLASSES], fontsize=10.5)
        axes[0].set_ylabel("End-to-End Dice (%)"); axes[0].set_ylim(0, 102); axes[0].grid(axis="y", alpha=0.3); axes[0].legend()
        axes[0].set_title("End-to-End Dice (%) theo Nhóm Bệnh")

        axes[1].set_xticks(cx); axes[1].set_xticklabels([c.capitalize() for c in TUMOR_CLASSES], fontsize=10.5)
        axes[1].set_ylabel("HD95 Mean (px — ↓ thấp hơn tốt hơn)"); axes[1].grid(axis="y", alpha=0.3); axes[1].legend()
        axes[1].set_title("End-to-End HD95 (px) trên Các ca Phát hiện đúng")

        plt.suptitle("Phân tích Kết quả End-to-End BRISC 2025 Test theo Từng Nhóm Bệnh", fontsize=13, fontweight="bold")
        plt.tight_layout()
        p2 = img_dir / "fig2_e2e_per_class_metrics.png"
        plt.savefig(p2, dpi=180, bbox_inches="tight")
        plt.close(fig)
        generated.append(str(p2))

    # Fig 3: False Positive Rate & Specificity across thresholds on No Tumor datasets
    if fp_results:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
        palette = ["#2563EB", "#D97706", "#059669", "#7C3AED"]
        for i, fp in enumerate(fp_results):
            rows = fp["threshold_sweep"]
            taus = [r["threshold"] for r in rows]
            fprs = [r["fpr_stage1_pct"] for r in rows]
            specs = [r["specificity_pct"] for r in rows]
            lbl = f"{fp['dataset']} (n={fp['n_total']})"
            col = palette[i % len(palette)]
            axes[0].plot(taus, fprs, marker="o", linewidth=2.2, color=col, label=lbl)
            axes[1].plot(taus, specs, marker="s", linewidth=2.2, color=col, label=lbl)
            for t_v, f_v, s_v in zip(taus, fprs, specs):
                axes[0].annotate(f"{f_v:.2f}%", (t_v, f_v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
                axes[1].annotate(f"{s_v:.2f}%", (t_v, s_v), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=8)

        axes[0].set_title("Tỷ lệ Dương tính Giả (FPR %) trên Ảnh No Tumor")
        axes[0].set_xlabel("Ngưỡng phát hiện τ"); axes[0].set_ylabel("False Positive Rate (%) ↓")
        axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8.5)

        axes[1].set_title("Độ Đặc hiệu / Tỷ lệ Ngắt sớm Đúng (Specificity %)")
        axes[1].set_xlabel("Ngưỡng phát hiện τ"); axes[1].set_ylabel("Specificity (%) ↑")
        axes[1].set_ylim(0, 103); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8.5)

        plt.suptitle("Kiểm thử False Positive trên Tập Ảnh Lành (No Tumor): BRISC 2025 vs Indk214 (DS2)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        p3 = img_dir / "fig3_fp_notumor_threshold_sweep.png"
        plt.savefig(p3, dpi=180, bbox_inches="tight")
        plt.close(fig)
        generated.append(str(p3))

    return generated


def _stat_val(summary: dict, metric: str, stat: str = "mean", scale: float = 1.0) -> float:
    v = summary.get(metric, {}).get(stat, float("nan"))
    return float(v) * scale if not np.isnan(v) else float("nan")


def _build_markdown_report(
    e2e_res: dict | None,
    fp_results: list[dict],
    cfg: PipelineConfig,
    report_path: Path,
) -> str:
    e2e_n_str = f"`n = {e2e_res['n_total']}`" if e2e_res is not None else "tập kiểm thử"
    lines = [
        "# BÁO CÁO THỰC NGHIỆM TUẦN 5 — Nguyễn Thanh Hải (`Nguyen_Thanh_Hai_tuan5`)\n",
        "**Nội dung thực hiện:**",
        f"1. **Kiểm thử End-to-End** trên tập **Test BRISC 2025 ({e2e_n_str})** bằng `BrainTumorCascadedPipeline` (`ViT-LoRA` + `AutoPrompt/ViTDetBoxHead` + `MedSAM-LoRA` + `Morphological Postprocess`).",
        "2. **False Positive Test** trên nhóm ảnh lành **`no_tumor`** của **BRISC 2025** và **BRAIN TUMOR DATASET: SEGMENTATION & CLASSIFICATION (`DS2: indk214`)**.\n",
        "---\n",
        "## 1. Cấu hình Pipeline & Tiền xử lý Kiểm thử",
        f"- `detection_threshold (τ)` = `{cfg.detection_threshold}` | `prompt_mode` mặc định = `{cfg.prompt_mode}` | `box_padding` = `{cfg.box_padding}`",
        f"- `use_skull_crop` = `{cfg.use_skull_crop}` | `use_clahe` = `{cfg.use_clahe}` (tắt xử lý lặp khi ảnh đầu vào đã qua chuẩn hóa Tuần 1)",
        f"- `use_fp16` = `{cfg.use_fp16}` | `enable_embedding_cache` = `{cfg.enable_embedding_cache}` | `postprocess` = `{cfg.postprocess.enabled}`\n",
    ]

    if e2e_res is not None:
        cls_m = e2e_res["classification"]
        det_m = e2e_res["detection_active"]
        lines.extend([
            "---\n",
            f"## 2. Kết quả Kiểm thử End-to-End trên BRISC 2025 Test (`n = {e2e_res['n_total']}`: `{e2e_res['n_tumor']}` có u, `{e2e_res['n_no_tumor']}` không u)\n",
            "### 2.1. Nhánh 1 — Phân loại Đa lớp & Sàng lọc Ngắt sớm (`Early Exit`)",
            f"- **Multiclass (4 lớp):** Test Accuracy = **`{cls_m['accuracy']*100:.2f}%`**, Macro F1 = **`{cls_m['f1']*100:.2f}%`**, Macro Recall = **`{cls_m['recall']*100:.2f}%`**, Macro ROC-AUC = **`{cls_m['auc']:.4f}`**.",
            f"- **Sàng lọc Có u / Không u tại `τ = {det_m['threshold']:.2f}`:** Sensitivity (Recall) = **`{det_m['recall']*100:.2f}%`**, Specificity = **`{det_m['specificity']*100:.2f}%`**, F1 = **`{det_m['f1']*100:.2f}%`** (`TP={det_m['tp']}`, `TN={det_m['tn']}`, `FP={det_m['fp']}`, `FN={det_m['fn']}`).\n",
            "| Chế độ Prompt | Phạm vi đánh giá | Mean Box IoU (%) | Raw Dice (%) | Post Dice (%) | ΔDice Post | Post IoU (%) | Post HD95 (px) | Mean Latency (ms) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for pmode, info in e2e_res["segmentation_by_prompt_mode"].items():
            loc = info["localization"]
            all_r = info["all_tumor_slices"]["raw"]
            all_p = info["all_tumor_slices"]["postprocess"]
            tp_r = info["detected_tp_slices"]["raw"]
            tp_p = info["detected_tp_slices"]["postprocess"]
            lat = info["latency_ms"]["mean_all"]
            lines.append(
                f"| `{pmode}` | All Tumor (`n={all_p.get('n', 0)}`) | {loc['mean_box_iou_all']*100:.2f} | "
                f"{_stat_val(all_r, 'dice', 'mean', 100):.2f} | **{_stat_val(all_p, 'dice', 'mean', 100):.2f}** | "
                f"{_stat_val(all_p, 'dice', 'mean', 100) - _stat_val(all_r, 'dice', 'mean', 100):+.2f}% | "
                f"{_stat_val(all_p, 'iou', 'mean', 100):.2f} | {_stat_val(all_p, 'hd95'):.2f} | {lat:.1f} |"
            )
            lines.append(
                f"| `{pmode}` | Detected TP (`n={tp_p.get('n', 0)}`) | {loc['mean_box_iou_tp']*100:.2f} | "
                f"{_stat_val(tp_r, 'dice', 'mean', 100):.2f} | **{_stat_val(tp_p, 'dice', 'mean', 100):.2f}** | "
                f"{_stat_val(tp_p, 'dice', 'mean', 100) - _stat_val(tp_r, 'dice', 'mean', 100):+.2f}% | "
                f"{_stat_val(tp_p, 'iou', 'mean', 100):.2f} | {_stat_val(tp_p, 'hd95'):.2f} | {info['latency_ms']['mean_tumor']:.1f} |"
            )

        lines.extend(["\n### 2.2. Kết quả End-to-End theo Từng Nhóm Bệnh (`Glioma`, `Meningioma`, `Pituitary`)\n"])
        lines.append("| Chế độ Prompt | Nhóm bệnh | Số mẫu (`TP / Tổng`) | All-Slices Dice (%) | TP Post Dice (%) | TP Post IoU (%) | TP Post HD95 (px) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for pmode, info in e2e_res["segmentation_by_prompt_mode"].items():
            for cname in TUMOR_CLASSES:
                pc = info["per_class"][cname]
                a_s = pc["all_slices"]
                t_s = pc["detected_tp"]
                lines.append(
                    f"| `{pmode}` | **{cname.capitalize()}** | {pc['n_detected_tp']} / {pc['n_total']} | "
                    f"{_stat_val(a_s, 'dice', 'mean', 100):.2f} | {_stat_val(t_s, 'dice', 'mean', 100):.2f} | "
                    f"{_stat_val(t_s, 'iou', 'mean', 100):.2f} | {_stat_val(t_s, 'hd95'):.2f} |"
                )

    if fp_results:
        lines.extend([
            "\n---\n",
            "## 3. Kiểm thử False Positive trên Ảnh `no_tumor` (BRISC 2025 & Indk214 DS2)\n",
            "| Tập Dữ liệu | Ngưỡng `τ` | Tổng `no_tumor` | Ngắt sớm đúng (`TN`) | Specificity (%) | Báo giả (`FP`) | FPR (%) | Ca FP có Mask sau Hậu xử lý | Diện tích Mask giả TB (px / %) | Latency TB (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for fp in fp_results:
            for r in fp["threshold_sweep"]:
                lines.append(
                    f"| {r['dataset']} | {r['threshold']:.2f} | {r['n_no_tumor']} | {r['tn_early_exit']} | "
                    f"**{r['specificity_pct']:.2f}%** | {r['fp_stage1_count']} | **{r['fpr_stage1_pct']:.2f}%** | "
                    f"{r['fp_nonempty_post']} | {r['fp_post_mean_px']:.1f} px ({r['fp_post_mean_area_pct']:.3f}%) | {r['mean_latency_ms']:.1f} |"
                )

        lines.extend(["\n### 3.1. Đối chứng khi Tắt Cơ chế Ngắt sớm (`No Gate: τ = 0.0`)\n"])
        lines.append("| Tập Dữ liệu | Số mẫu kiểm định | Ca sinh Mask giả (>0px) | FPR không có Early Exit (%) | Diện tích Mask giả TB (px / %) | Latency TB (ms) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for fp in fp_results:
            ng = fp.get("no_gate_baseline")
            if ng:
                lines.append(
                    f"| {ng['dataset']} | {ng['n_tested']} | {ng['fp_nonempty_post']} | **{ng['fpr_no_gate_pct']:.2f}%** | "
                    f"{ng['post_mean_px']:.1f} px ({ng['post_mean_area_pct']:.3f}%) | {ng['mean_latency_ms']:.1f} |"
                )

    text = "\n".join(lines) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vit-ckpt", required=True, help="Checkpoint ViT-LoRA (Tuần 3: loss_best.pth hoặc best_lora.pt)")
    ap.add_argument("--medsam-ckpt", default="checkpoints/medsam_vit_b.pth", help="Đường dẫn medsam_vit_b.pth gốc")
    ap.add_argument("--medsam-lora-ckpt", required=True, help="Checkpoint MedSAM-LoRA (Tuần 4: best_medsam_lora.pt)")
    ap.add_argument("--vit-lora-r", type=int, default=8)
    ap.add_argument("--vit-lora-alpha", type=float, default=16.0)
    ap.add_argument("--medsam-lora-r", type=int, default=8)
    ap.add_argument("--medsam-lora-alpha", type=float, default=16.0)
    ap.add_argument("--ds3-ann", default="dataset/ds3_annotations.json", help="Annotation JSON của BRISC 2025")
    ap.add_argument("--ds2-ann", default="dataset/ds2_annotations.json", help="Annotation JSON của Indk214 (DS2)")
    ap.add_argument("--root", default=".", help="Thư mục gốc dự án chứa dataset/")
    ap.add_argument("--threshold", type=float, default=0.35, help="Ngưỡng sàng lọc mặc định τ")
    ap.add_argument("--thresholds", nargs="+", type=float, default=list(DEFAULT_THRESHOLDS))
    ap.add_argument("--prompt-modes", nargs="+", choices=["hybrid", "box"], default=["hybrid", "box"])
    ap.add_argument("--box-padding", type=float, default=0.0)
    ap.add_argument("--use-skull-crop", action="store_true", help="Bật cắt sọ lại (mặc định tắt vì ảnh ds2/ds3 đã chuẩn hóa)")
    ap.add_argument("--use-clahe", action="store_true", help="Bật CLAHE lại (mặc định tắt vì ảnh ds2/ds3 đã CLAHE)")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--merge-lora", action="store_true")
    ap.add_argument("--no-postprocess", action="store_true")
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--skip-fp", action="store_true")
    ap.add_argument("--e2e-limit", type=int, default=0, help="0 = chạy toàn bộ 900 ảnh Test BRISC 2025")
    ap.add_argument("--fp-ds2-all", action="store_true", help="Ngoài DS2 Test (282 ảnh), chạy thêm toàn bộ 2.000 ảnh no_tumor DS2")
    ap.add_argument("--fp-limit", type=int, default=0, help="Giới hạn số ảnh mỗi tập FP (0 = chạy hết)")
    ap.add_argument("--no-gate-limit", type=int, default=50, help="Số ảnh đối chứng khi tắt Early Exit (τ=0.0)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True, help="Thư mục lưu báo cáo & biểu đồ (VD: reports/tuan5/hai)")
    ap.add_argument("--fig-dir", default=None, help="Thư mục lưu biểu đồ riêng (mặc định <out>/figures)")
    args = ap.parse_args(argv)
    validate_device(args.device)

    root = Path(args.root)
    out_dir = Path(args.out)
    fig_dir = Path(args.fig_dir) if args.fig_dir else (out_dir / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cfg = PipelineConfig(
        use_skull_crop=args.use_skull_crop,
        use_clahe=args.use_clahe,
        detection_threshold=args.threshold,
        prompt_mode=args.prompt_modes[0],
        box_padding=args.box_padding,
        use_fp16=not args.no_fp16,
        enable_embedding_cache=True,
        cache_max_size=16,
        merge_lora_weights=args.merge_lora,
        postprocess=PostProcessConfig(enabled=not args.no_postprocess),
    )

    print("Đang nạp mô hình End-to-End (ViT-LoRA + MedSAM-LoRA)...", flush=True)
    pipeline = BrainTumorCascadedPipeline.from_checkpoints(
        vit_ckpt=args.vit_ckpt,
        medsam_base_ckpt=args.medsam_ckpt,
        medsam_lora_ckpt=args.medsam_lora_ckpt,
        vit_lora_r=args.vit_lora_r,
        vit_lora_alpha=args.vit_lora_alpha,
        medsam_lora_r=args.medsam_lora_r,
        medsam_lora_alpha=args.medsam_lora_alpha,
        config=cfg,
        device=args.device,
    )

    e2e_res = None
    if not args.skip_e2e:
        ds3_test = load_records(
            Path(args.ds3_ann), root=root, split="test", only_no_tumor=False, limit=args.e2e_limit, seed=args.seed
        )
        print(f"\n=== 1. KIỂM THỬ END-TO-END TRÊN BRISC 2025 TEST (n={len(ds3_test)}) ===", flush=True)
        e2e_res = evaluate_end_to_end(
            pipeline,
            ds3_test,
            prompt_modes=args.prompt_modes,
            thresholds=args.thresholds,
            save_visuals_dir=fig_dir / "e2e_samples",
        )
        _save_csv(out_dir / "e2e_brisc2025_per_sample.csv", e2e_res.pop("per_sample_rows"))
        _save_json(out_dir / "e2e_brisc2025_summary.json", e2e_res)

        # Xuất bảng CSV tóm tắt gọn
        e2e_rows = []
        for pm, info in e2e_res["segmentation_by_prompt_mode"].items():
            for cname in TUMOR_CLASSES:
                pc = info["per_class"][cname]
                e2e_rows.append({
                    "prompt_mode": pm,
                    "class": cname,
                    "n_total": pc["n_total"],
                    "n_detected_tp": pc["n_detected_tp"],
                    "all_dice_pct": round(_stat_val(pc["all_slices"], "dice", "mean", 100), 2),
                    "tp_post_dice_pct": round(_stat_val(pc["detected_tp"], "dice", "mean", 100), 2),
                    "tp_post_iou_pct": round(_stat_val(pc["detected_tp"], "iou", "mean", 100), 2),
                    "tp_post_hd95_px": round(_stat_val(pc["detected_tp"], "hd95", "mean", 1.0), 2),
                })
        _save_csv(out_dir / "e2e_brisc2025_per_class.csv", e2e_rows)

    fp_results = []
    if not args.skip_fp:
        print("\n=== 2. KIỂM THỬ FALSE POSITIVE TRÊN ẢNH NO TUMOR ===", flush=True)
        fp_configs = [
            ("BRISC2025_Test", Path(args.ds3_ann), "test"),
            ("Indk214_DS2_Test", Path(args.ds2_ann), "test"),
        ]
        if args.fp_ds2_all:
            fp_configs.append(("Indk214_DS2_All", Path(args.ds2_ann), None))

        all_fp_sweep = []
        all_fp_samples = []
        all_nogate = []
        for ds_lbl, ann_p, sp in fp_configs:
            if not ann_p.is_file():
                print(f"[Cảnh báo] Không tìm thấy {ann_p}, bỏ qua {ds_lbl}.")
                continue
            nt_recs = load_records(ann_p, root=root, split=sp, only_no_tumor=True, limit=args.fp_limit, seed=args.seed)
            if not nt_recs:
                print(f"[Cảnh báo] Không có mẫu no_tumor trong {ds_lbl}.")
                continue
            print(f"-> Đang test False Positive cho {ds_lbl} (n={len(nt_recs)})...", flush=True)
            fp_out = evaluate_false_positives(
                pipeline,
                nt_recs,
                dataset_label=ds_lbl,
                thresholds=args.thresholds,
                prompt_mode=args.prompt_modes[0],
                no_gate_limit=args.no_gate_limit,
                save_fp_visuals_dir=fig_dir / "fp_cases",
                seed=args.seed,
            )
            all_fp_sweep.extend(fp_out["threshold_sweep"])
            all_fp_samples.extend(fp_out.pop("per_sample_rows"))
            if fp_out.get("no_gate_baseline"):
                all_nogate.append(fp_out["no_gate_baseline"])
            fp_results.append(fp_out)

        _save_csv(out_dir / "fp_notumor_threshold_sweep.csv", all_fp_sweep)
        _save_csv(out_dir / "fp_notumor_per_sample.csv", all_fp_samples)
        if all_nogate:
            _save_csv(out_dir / "fp_notumor_no_gate_baseline.csv", all_nogate)
        _save_json(out_dir / "fp_notumor_summary.json", fp_results)

    figs = _plot_week5_figures(e2e_res, fp_results, fig_dir)
    _build_markdown_report(e2e_res, fp_results, cfg, out_dir / "BAO_CAO_TUAN5_HAI.md")
    print(f"\n✅ Hoàn thành toàn bộ kiểm thử Tuần 5! Đã lưu báo cáo tại {out_dir / 'BAO_CAO_TUAN5_HAI.md'}")
    print(f"   Biểu đồ đã tạo ({len(figs)}): {figs}")


if __name__ == "__main__":
    main()
