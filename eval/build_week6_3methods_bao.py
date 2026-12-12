"""Tổng hợp đối sánh định lượng 3 phương pháp: SAM gốc, MedSAM, ViTSAM+LoRA (Tuần 6 — Lâm Gia Bảo).

Script đọc trực tiếp các tệp kết quả gốc (JSON/CSV) từ Tuần 2 đến Tuần 5 trên 4 bộ dữ liệu
(DS1 Navoneel, DS2 indk214, DS3 BRISC 2025, DS4 BraTS2020), thực hiện kiểm định ghép cặp
trên cùng tập mẫu, xuất 5 bảng CSV chuẩn hóa, 1 tệp JSON tổng hợp kèm nguồn gốc dữ liệu
và 3 biểu đồ tổng quan đặt tại ``image/tuan6/bao/``.

Chạy từ thư mục gốc repository:
    python -m eval.build_week6_3methods_bao
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, wilcoxon

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "y")


def _iou_pct(entry: Dict[str, Any]) -> float:
    for k in ("IoU Mean (%)", "Mask IoU Mean (%)"):
        if k in entry:
            return float(entry[k])
    raise KeyError(f"Missing IoU Mean (%) key in {list(entry.keys())}")


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _r2(val: Optional[float]) -> Optional[float]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    return round(float(val), 2)


def _r4(val: Optional[float]) -> Optional[float]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    return round(float(val), 4)


def _paired_summary(
    a: np.ndarray,
    b: np.ndarray,
    higher_is_better: bool = True,
) -> Dict[str, Any]:
    """Tính chênh lệch ghép cặp (b - a), win-rate của b so với a và p-value Wilcoxon."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    diff = b - a
    if len(diff) == 0:
        return {
            "n": 0,
            "mean_a": float("nan"),
            "mean_b": float("nan"),
            "delta_mean": float("nan"),
            "delta_median": float("nan"),
            "win_rate_pct": 0.0,
            "wilcoxon_p": 1.0,
        }
    if higher_is_better:
        win_rate = float(np.mean(diff > 0)) * 100.0
    else:
        win_rate = float(np.mean(diff < 0)) * 100.0

    nz = diff[diff != 0.0]
    if len(nz) > 0:
        _, p_val = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        p_val_f = float(p_val)
    else:
        p_val_f = 1.0

    return {
        "n": int(len(diff)),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "delta_mean": float(np.mean(diff)),
        "delta_median": float(np.median(diff)),
        "win_rate_pct": round(win_rate, 2),
        "wilcoxon_p": p_val_f,
    }


def _normalize_ds2_key(sample_id: str) -> Tuple[str, str]:
    """Chuẩn hóa sample_id của Huy Tuần 4 sang khóa group trong oracle_results.csv Tuần 2."""
    parts = sample_id.replace("\\", "/").split("/")
    cls_folder = parts[-2].strip().lower().replace(" ", "_")
    cls_name = "pituitary" if "pituitary" in cls_folder else cls_folder
    stem = Path(parts[-1]).stem.lower()
    return cls_name, f"{cls_folder}_{stem}"


def load_all_sources(repo_root: Path) -> Dict[str, Any]:
    """Đọc toàn bộ nguồn số liệu gốc từ Tuần 2 đến Tuần 6."""
    return {
        "w2_summary": _read_csv(repo_root / "reports/tuan2/week2/summary_table.csv"),
        "w2_val_summary": _read_csv(repo_root / "reports/tuan2/week2/val_protocol/summary_table.csv"),
        "w2_ds2_oracle": _read_csv(repo_root / "reports/tuan2/week2/ds2/oracle_results.csv"),
        "w2_strata_blur": _read_csv(repo_root / "reports/tuan2/week2/strata_blur.csv"),
        "w2_strata_size": _read_csv(repo_root / "reports/tuan2/week2/strata_size.csv"),
        "w2_ds4_run_info": _read_json(repo_root / "reports/tuan2/week2/ds4/run_info.json"),
        "w2_sam_everything_stats": _read_json(repo_root / "reports/tuan2/brisc2025/sam_everything/sam_everything_stats.json"),
        "w2_sam_everything_csv": _read_csv(repo_root / "reports/tuan2/brisc2025/sam_everything/sam_everything_per_image.csv"),
        "w2_brisc_medsam_50": _read_json(repo_root / "reports/tuan2/brisc2025/segmentation/medsam_oracle_box_metrics.json"),
        "w4_huy_eval": _read_json(repo_root / "reports/tuan4/medsam_lora_huy/results/evaluation_summary.json"),
        "w4_huy_preds": _read_csv(repo_root / "reports/tuan4/medsam_lora_huy/results/segmentation_predictions.csv"),
        "w4_hai_summary": _read_json(repo_root / "reports/tuan4/medsam_lora_hai/week4_hai_summary.json"),
        "w4_hai_preds": _read_csv(repo_root / "reports/tuan4/medsam_lora_hai/per_sample_predictions.csv"),
        "w4_bao_comp": _read_json(repo_root / "reports/tuan4/medsam_lora_bao/comparison_week2_vs_week4.json"),
        "w4_bao_cases": _read_csv(repo_root / "reports/tuan4/medsam_lora_bao/per_case_comparison.csv"),
        "w5_huy_ds1": _read_json(repo_root / "reports/tuan5/huy_ds12/results/ds1_summary.json"),
        "w5_huy_g40": _read_json(repo_root / "reports/tuan5/huy_ds12/results/ds1_gold40_summary.json"),
        "w5_huy_ds2": _read_json(repo_root / "reports/tuan5/huy_ds12/results/ds2_summary.json"),
        "w5_huy_ds2_preds": _read_csv(repo_root / "reports/tuan5/huy_ds12/results/ds2_predictions.csv"),
        "w5_hai_summary": _read_json(repo_root / "reports/tuan5/hai/e2e_brisc2025_summary.json"),
        "w5_hai_preds": _read_csv(repo_root / "reports/tuan5/hai/e2e_brisc2025_per_sample.csv"),
        "w5_hai_fp": _read_json(repo_root / "reports/tuan5/hai/fp_notumor_summary.json"),
        "w5_bao_e2e": _read_json(repo_root / "reports/tuan5/bao/e2e_brats2020_summary.json"),
        "w5_bao_preds": _read_csv(repo_root / "reports/tuan5/bao/e2e_brats2020_per_sample.csv"),
        "w5_bao_hw": _read_json(repo_root / "reports/tuan5/bao/hardware_profiling.json"),
        "w5_bao_params": _read_json(repo_root / "reports/tuan5/bao/parameter_profile.json"),
        "w6_master_3methods": _read_csv(repo_root / "reports/tuan6/master_3methods_baseline_table.csv"),
    }


def _find_w2_metric(rows: Sequence[Dict[str, str]], ds: str, method: str, metric: str, col: str = "case_mean") -> float:
    for r in rows:
        if r["dataset"] == ds and r["method"] == method and r["metric"] == metric:
            return float(r[col])
    raise KeyError(f"Missing Week 2 entry: {ds}/{method}/{metric}")


def _find_huy_group(eval_json: Dict[str, Any], variant: str, split: str, prompt: str, padding: float) -> Dict[str, Any]:
    for g in eval_json["groups"]:
        if (
            g["variant"] == variant
            and g["split"] == split
            and g["prompt"] == prompt
            and abs(float(g["padding"]) - padding) < 1e-6
        ):
            return g
    raise KeyError(f"Missing Huy group: {variant}/{split}/{prompt}/{padding}")


def build_ds2_matched_test(src: Dict[str, Any]) -> Dict[str, Any]:
    """Khớp 1-1 đúng 329 ảnh test của DS2 giữa Tuần 2 (SAM, MedSAM) và Tuần 4 (MedSAM, MedSAM-LoRA)."""
    w2_map = {r["group"].strip().lower(): r for r in src["w2_ds2_oracle"]}

    def _collect_huy(variant: str, prompt: str, pad: float = 0.0) -> Dict[str, Tuple[str, Dict[str, str]]]:
        out: Dict[str, Tuple[str, Dict[str, str]]] = {}
        for r in src["w4_huy_preds"]:
            if (
                r["split"] == "test"
                and r["variant"] == variant
                and r["prompt"] == prompt
                and abs(float(r["padding"]) - pad) < 1e-6
            ):
                cls_name, key = _normalize_ds2_key(r["sample_id"])
                out[key] = (cls_name, r)
        return out

    lora_ora = _collect_huy("lora", "oracle_gt", 0.0)
    pre_ora = _collect_huy("pretrained", "oracle_gt", 0.0)
    lora_auto = _collect_huy("lora", "auto", 0.0)
    pre_auto = _collect_huy("pretrained", "auto", 0.0)

    keys = sorted(k for k in lora_ora if k in w2_map and k in pre_ora and k in lora_auto and k in pre_auto)
    if len(keys) != 329:
        raise RuntimeError(f"Expected 329 matched DS2 test images, got {len(keys)}")

    def _agg(subset_keys: Sequence[str]) -> Dict[str, Any]:
        sam_d = np.array([float(w2_map[k]["dice_sam"]) for k in subset_keys])
        sam_i = np.array([float(w2_map[k]["iou_sam"]) for k in subset_keys])
        bf_d = np.array([float(w2_map[k]["dice_boxfill"]) for k in subset_keys])
        med_ora_d = np.array([float(pre_ora[k][1]["dice"]) for k in subset_keys])
        med_ora_i = np.array([float(pre_ora[k][1]["iou"]) for k in subset_keys])
        med_ora_h = np.array([float(pre_ora[k][1]["hd95_pixels"]) for k in subset_keys])
        med_auto_d = np.array([float(pre_auto[k][1]["dice"]) for k in subset_keys])
        med_auto_i = np.array([float(pre_auto[k][1]["iou"]) for k in subset_keys])
        med_auto_h = np.array([float(pre_auto[k][1]["hd95_pixels"]) for k in subset_keys])
        lora_ora_d = np.array([float(lora_ora[k][1]["dice"]) for k in subset_keys])
        lora_ora_i = np.array([float(lora_ora[k][1]["iou"]) for k in subset_keys])
        lora_ora_h = np.array([float(lora_ora[k][1]["hd95_pixels"]) for k in subset_keys])
        lora_auto_d = np.array([float(lora_auto[k][1]["dice"]) for k in subset_keys])
        lora_auto_i = np.array([float(lora_auto[k][1]["iou"]) for k in subset_keys])
        lora_auto_h = np.array([float(lora_auto[k][1]["hd95_pixels"]) for k in subset_keys])

        return {
            "n": len(subset_keys),
            "sam_oracle": {"dice": float(np.mean(sam_d)), "iou": float(np.mean(sam_i))},
            "boxfill": {"dice": float(np.mean(bf_d))},
            "medsam_oracle": {"dice": float(np.mean(med_ora_d)), "iou": float(np.mean(med_ora_i)), "hd95": float(np.mean(med_ora_h))},
            "medsam_auto": {"dice": float(np.mean(med_auto_d)), "iou": float(np.mean(med_auto_i)), "hd95": float(np.mean(med_auto_h))},
            "lora_oracle": {"dice": float(np.mean(lora_ora_d)), "iou": float(np.mean(lora_ora_i)), "hd95": float(np.mean(lora_ora_h))},
            "lora_auto": {"dice": float(np.mean(lora_auto_d)), "iou": float(np.mean(lora_auto_i)), "hd95": float(np.mean(lora_auto_h))},
            "paired_lora_vs_sam_oracle_dice": _paired_summary(sam_d * 100.0, lora_ora_d * 100.0, higher_is_better=True),
            "paired_lora_vs_sam_oracle_iou": _paired_summary(sam_i * 100.0, lora_ora_i * 100.0, higher_is_better=True),
            "paired_lora_vs_medsam_oracle_dice": _paired_summary(med_ora_d * 100.0, lora_ora_d * 100.0, higher_is_better=True),
            "paired_lora_vs_medsam_oracle_iou": _paired_summary(med_ora_i * 100.0, lora_ora_i * 100.0, higher_is_better=True),
            "paired_lora_vs_medsam_oracle_hd95": _paired_summary(med_ora_h, lora_ora_h, higher_is_better=False),
            "paired_lora_vs_medsam_auto_dice": _paired_summary(med_auto_d * 100.0, lora_auto_d * 100.0, higher_is_better=True),
            "paired_lora_vs_medsam_auto_hd95": _paired_summary(med_auto_h, lora_auto_h, higher_is_better=False),
        }

    per_class = {}
    for cls in ("glioma", "meningioma", "pituitary"):
        cls_keys = [k for k in keys if lora_ora[k][0] == cls]
        per_class[cls] = _agg(cls_keys)

    return {"overall": _agg(keys), "per_class": per_class}


def build_ds3_paired_stats(src: Dict[str, Any]) -> Dict[str, Any]:
    """Tính chỉ số ghép cặp trên 719 ảnh test BRISC 2025 giữa MedSAM Zero-shot và MedSAM-LoRA."""
    zs_map: Dict[int, Dict[str, str]] = {}
    lora_map: Dict[int, Dict[str, str]] = {}
    for r in src["w4_hai_preds"]:
        if float(r["box_jitter_px"]) != 0.0:
            continue
        idx = int(r["idx"])
        if r["model_tag"] == "Zero-shot MedSAM (Box)":
            zs_map[idx] = r
        elif r["model_tag"] == "MedSAM-LoRA r=8 (Box)":
            lora_map[idx] = r

    ids = sorted(i for i in zs_map if i in lora_map)
    if len(ids) != 719:
        raise RuntimeError(f"Expected 719 matched DS3 test images, got {len(ids)}")

    def _agg(subset_ids: Sequence[int]) -> Dict[str, Any]:
        zs_d = np.array([float(zs_map[i]["dice"]) * 100.0 for i in subset_ids])
        zs_i = np.array([float(zs_map[i]["iou"]) * 100.0 for i in subset_ids])
        zs_h = np.array([float(zs_map[i]["hd95"]) for i in subset_ids])
        lr_d = np.array([float(lora_map[i]["dice"]) * 100.0 for i in subset_ids])
        lr_i = np.array([float(lora_map[i]["iou"]) * 100.0 for i in subset_ids])
        lr_h = np.array([float(lora_map[i]["hd95"]) for i in subset_ids])
        return {
            "n": len(subset_ids),
            "zs_dice": float(np.mean(zs_d)),
            "zs_iou": float(np.mean(zs_i)),
            "zs_hd95": float(np.mean(zs_h)),
            "lora_dice": float(np.mean(lr_d)),
            "lora_iou": float(np.mean(lr_i)),
            "lora_hd95": float(np.mean(lr_h)),
            "paired_dice": _paired_summary(zs_d, lr_d, higher_is_better=True),
            "paired_iou": _paired_summary(zs_i, lr_i, higher_is_better=True),
            "paired_hd95": _paired_summary(zs_h, lr_h, higher_is_better=False),
        }

    per_class = {}
    for cls in ("glioma", "meningioma", "pituitary"):
        c_ids = [i for i in ids if zs_map[i]["class"].strip().lower() == cls]
        per_class[cls] = _agg(c_ids)

    return {"overall": _agg(ids), "per_class": per_class}


def compute_box_mask_correlations(src: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Tính tương quan Pearson giữa Box IoU tự động và Mask Dice End-to-End trên DS2, DS3, DS4."""
    # DS2 (329 segmentation test — 0 FN trên nhóm segmentation)
    ds2_seg = [r for r in src["w5_huy_ds2_preds"] if r["source"] == "segmentation"]
    ds2_box = np.array([float(r["box_iou"]) for r in ds2_seg])
    ds2_mask = np.array([float(r["dice_final"]) for r in ds2_seg])
    r2_val, p2_val = pearsonr(ds2_box, ds2_mask)

    # DS3 (719 tumor test, box mode: cả all_tumor và detected_tp)
    ds3_seg = [r for r in src["w5_hai_preds"] if r["prompt_mode"] == "box" and int(r["has_tumor_gt"]) == 1]
    ds3_box = np.array([float(r["box_iou"]) if r["box_iou"] not in ("", "nan", "None") else 0.0 for r in ds3_seg])
    ds3_mask = np.array([float(r["post_dice"]) for r in ds3_seg])
    r3_all, p3_all = pearsonr(ds3_box, ds3_mask)
    ds3_tp = [r for r in ds3_seg if not _parse_bool(r.get("early_exit"))]
    r3_tp, _ = pearsonr(
        np.array([float(r["box_iou"]) for r in ds3_tp]),
        np.array([float(r["post_dice"]) for r in ds3_tp]),
    )

    # DS4 (3,373 tumor test slices: cả all_tumor và detected_tp)
    ds4_seg = [r for r in src["w5_bao_preds"] if int(r["gt_tumor"]) == 1]
    ds4_box = np.array([float(r["box_iou"]) if r["box_iou"] not in ("", "nan", "None") else 0.0 for r in ds4_seg])
    ds4_mask = np.array([float(r["post_dice"]) for r in ds4_seg])
    r4_all, p4_all = pearsonr(ds4_box, ds4_mask)
    ds4_tp = [r for r in ds4_seg if int(r["pred_tumor"]) == 1]
    r4_tp, _ = pearsonr(
        np.array([float(r["box_iou"]) for r in ds4_tp]),
        np.array([float(r["post_dice"]) for r in ds4_tp]),
    )

    return {
        "DS2_indk214": {
            "n": len(ds2_seg),
            "n_tp": len(ds2_seg),
            "mean_box_iou_pct": round(float(np.mean(ds2_box)) * 100.0, 2),
            "mean_box_iou_tp_pct": round(float(np.mean(ds2_box)) * 100.0, 2),
            "mean_mask_dice_pct": round(float(np.mean(ds2_mask)) * 100.0, 2),
            "pearson_r_all": round(float(r2_val), 4),
            "pearson_r_tp": round(float(r2_val), 4),
            "p_value": float(p2_val),
        },
        "DS3_BRISC2025": {
            "n": len(ds3_seg),
            "n_tp": len(ds3_tp),
            "mean_box_iou_pct": round(float(np.mean(ds3_box)) * 100.0, 2),
            "mean_box_iou_tp_pct": round(float(np.mean([float(r["box_iou"]) for r in ds3_tp])) * 100.0, 2),
            "mean_mask_dice_pct": round(float(np.mean(ds3_mask)) * 100.0, 2),
            "pearson_r_all": round(float(r3_all), 4),
            "pearson_r_tp": round(float(r3_tp), 4),
            "p_value": float(p3_all),
        },
        "DS4_BraTS2020": {
            "n": len(ds4_seg),
            "n_tp": len(ds4_tp),
            "mean_box_iou_pct": round(float(np.mean(ds4_box)) * 100.0, 2),
            "mean_box_iou_tp_pct": round(float(np.mean([float(r["box_iou"]) for r in ds4_tp])) * 100.0, 2),
            "mean_mask_dice_pct": round(float(np.mean(ds4_mask)) * 100.0, 2),
            "pearson_r_all": round(float(r4_all), 4),
            "pearson_r_tp": round(float(r4_tp), 4),
            "p_value": float(p4_all),
        },
    }


def build_all_tables(repo_root: Path) -> Dict[str, Any]:
    """Tổng hợp toàn bộ 5 bảng định lượng và số liệu thống kê kiểm chứng."""
    src = load_all_sources(repo_root)
    ds2_m = build_ds2_matched_test(src)
    ds3_p = build_ds3_paired_stats(src)
    corrs = compute_box_mask_correlations(src)

    # Tham chiếu nhanh
    w2_ds2_sam_d = _find_w2_metric(src["w2_summary"], "ds2", "SAM", "DICE") * 100.0
    w2_ds2_sam_i = _find_w2_metric(src["w2_summary"], "ds2", "SAM", "IOU") * 100.0
    w2_ds2_med_d = _find_w2_metric(src["w2_summary"], "ds2", "MedSAM", "DICE") * 100.0
    w2_ds2_med_i = _find_w2_metric(src["w2_summary"], "ds2", "MedSAM", "IOU") * 100.0
    w2_ds4_sam_case_d = _find_w2_metric(src["w2_summary"], "ds4", "SAM", "DICE", "case_mean") * 100.0
    w2_ds4_sam_case_i = _find_w2_metric(src["w2_summary"], "ds4", "SAM", "IOU", "case_mean") * 100.0
    w2_ds4_med_val_d = _find_w2_metric(src["w2_summary"], "ds4", "MedSAM", "DICE", "case_mean") * 100.0

    se_stats = src["w2_sam_everything_stats"]
    se_best_dice = se_stats["overall"]["gt_subset_mean_best_tumor_dice"] * 100.0
    se_nontumor_pct = se_stats["overall"]["gt_subset_non_tumor_mask_pct"]

    huy_pre_ora = _find_huy_group(src["w4_huy_eval"], "pretrained", "test", "oracle_gt", 0.0)["overall"]
    huy_pre_auto = _find_huy_group(src["w4_huy_eval"], "pretrained", "test", "auto", 0.0)["overall"]
    huy_lora_ora = _find_huy_group(src["w4_huy_eval"], "lora", "test", "oracle_gt", 0.0)["overall"]
    huy_lora_auto = _find_huy_group(src["w4_huy_eval"], "lora", "test", "auto", 0.0)["overall"]

    ds1_det = src["w5_huy_ds1"]["detection_all"]
    ds1_g40 = src["w5_huy_g40"]["all_40"]
    ds2_w5 = src["w5_huy_ds2"]
    ds3_w4_zs = next(x for x in src["w4_hai_summary"]["overall_oracle"] if x["Mô hình"].startswith("Zero-shot"))
    ds3_w4_lora = next(
        x for x in src["w4_hai_summary"]["overall_oracle"]
        if x["Mô hình"] == "MedSAM-LoRA (r=8)" and x["Chiến lược Prompt"] == "Box-only"
    )
    ds3_w4_jit = next(
        x for x in src["w4_hai_summary"]["overall_perturbed"]
        if x["Chiến lược Prompt"] == "Box-only"
    )
    ds3_w5 = src["w5_hai_summary"]
    ds3_w5_box = ds3_w5["segmentation_by_prompt_mode"]["box"]

    ds4_w4_c = src["w4_bao_comp"]["case_level"]
    ds4_w4_s = src["w4_bao_comp"]["slice_level"]
    ds4_w5 = src["w5_bao_e2e"]

    # ------------------------------------------------------------------
    # BẢNG 1: Tổng hợp định lượng 3 phương pháp trên cả 4 bộ dữ liệu
    # ------------------------------------------------------------------
    table1: List[Dict[str, Any]] = [
        # DS1 Navoneel
        {
            "dataset": "DS1: Navoneel",
            "method_group": "1. SAM gốc",
            "variant": "Everything Mode (Không Prompt)",
            "eval_scope": "25 ảnh DS1 (50 ảnh chung DS1+DS3)",
            "prompt_type": "Không Prompt (Lưới 32x32)",
            "cls_acc_pct": None,
            "tumor_recall_pct": None,
            "specificity_pct": None,
            "mask_dice_pct": None,
            "mask_iou_pct": None,
            "hd95_px": None,
            "hd95_unit": "-",
            "note": f"TB {se_stats['by_source']['Dataset_1']['avg_masks']:.2f} mask/ảnh; {se_stats['by_source']['Dataset_1']['avg_pct_large']:.2f}% mask lớn bắt sọ/não lành (max {se_stats['by_source']['Dataset_1']['max_coverage_pct']:.2f}% diện tích)",
            "source_file": "reports/tuan2/brisc2025/sam_everything/sam_everything_stats.json",
        },
        {
            "dataset": "DS1: Navoneel",
            "method_group": "3. ViTSAM + LoRA",
            "variant": "End-to-End Tự động (5-Fold OOF + Rollout/LayerCAM)",
            "eval_scope": "253 ảnh phân loại; 40 ảnh Navoneel-40 phân vùng",
            "prompt_type": "Tự động giám sát yếu (Rollout+LayerCAM)",
            "cls_acc_pct": _r2(ds1_det["accuracy"] * 100.0),
            "tumor_recall_pct": _r2(ds1_det["recall"] * 100.0),
            "specificity_pct": _r2(ds1_det["specificity"] * 100.0),
            "mask_dice_pct": _r2(ds1_g40["dice_final"]["mean"] * 100.0),
            "mask_iou_pct": _r2(ds1_g40["iou_final"]["mean"] * 100.0),
            "hd95_px": None,
            "hd95_unit": "-",
            "note": f"Median Dice={ds1_g40['dice_final']['median']*100:.2f}%; dùng adapter MedSAM-LoRA chuyển miền từ DS2 (không train mask trên DS1)",
            "source_file": "reports/tuan5/huy_ds12/results/ds1_summary.json; ds1_gold40_summary.json",
        },
        # DS2 indk214
        {
            "dataset": "DS2: indk214",
            "method_group": "1. SAM gốc",
            "variant": "Zero-shot Oracle GT Box (Khớp 329 test / Toàn tập 2.192)",
            "eval_scope": "329 test khớp mẫu (2.192 toàn tập)",
            "prompt_type": "Oracle GT Box (Thủ công)",
            "cls_acc_pct": None,
            "tumor_recall_pct": None,
            "specificity_pct": None,
            "mask_dice_pct": _r2(ds2_m["overall"]["sam_oracle"]["dice"] * 100.0),
            "mask_iou_pct": _r2(ds2_m["overall"]["sam_oracle"]["iou"] * 100.0),
            "hd95_px": None,
            "hd95_unit": "-",
            "note": f"Toàn tập n=2.192: Dice={w2_ds2_sam_d:.2f}%, IoU={w2_ds2_sam_i:.2f}% (Box-fill={ds2_m['overall']['boxfill']['dice']*100:.2f}%)",
            "source_file": "reports/tuan2/week2/ds2/oracle_results.csv; summary_table.csv",
        },
        {
            "dataset": "DS2: indk214",
            "method_group": "2. MedSAM",
            "variant": "Zero-shot Oracle GT Box (0% padding)",
            "eval_scope": "329 test khớp mẫu (2.192 toàn tập)",
            "prompt_type": "Oracle GT Box (Thủ công)",
            "cls_acc_pct": None,
            "tumor_recall_pct": None,
            "specificity_pct": None,
            "mask_dice_pct": _r2(huy_pre_ora["dice"]["mean"] * 100.0),
            "mask_iou_pct": _r2(huy_pre_ora["iou"]["mean"] * 100.0),
            "hd95_px": _r2(huy_pre_ora["hd95_pixels"]["mean"]),
            "hd95_unit": "px (ảnh crop gốc)",
            "note": f"Toàn tập n=2.192: Dice={w2_ds2_med_d:.2f}%, IoU={w2_ds2_med_i:.2f}% (khớp 0,00% giữa Tuần 2 & Tuần 4 trên 329 test)",
            "source_file": "reports/tuan4/medsam_lora_huy/results/evaluation_summary.json",
        },
        {
            "dataset": "DS2: indk214",
            "method_group": "2. MedSAM",
            "variant": "Zero-shot + Hộp ViT tự sinh (Auto-Box, 0% padding)",
            "eval_scope": "329 test segmentation",
            "prompt_type": "Auto ViTDetBoxHead (Tuần 3)",
            "cls_acc_pct": None,
            "tumor_recall_pct": None,
            "specificity_pct": None,
            "mask_dice_pct": _r2(huy_pre_auto["dice"]["mean"] * 100.0),
            "mask_iou_pct": _r2(huy_pre_auto["iou"]["mean"] * 100.0),
            "hd95_px": _r2(huy_pre_auto["hd95_pixels"]["mean"]),
            "hd95_unit": "px (ảnh crop gốc)",
            "note": "Đối chứng trực tiếp cùng hộp ViT đầu vào (không fine-tune LoRA cho MedSAM)",
            "source_file": "reports/tuan4/medsam_lora_huy/results/evaluation_summary.json",
        },
        {
            "dataset": "DS2: indk214",
            "method_group": "3a. ViTSAM + LoRA (Oracle)",
            "variant": "MedSAM-LoRA (r=8) + Oracle GT Box (Cận trên, Tuần 4)",
            "eval_scope": "329 test segmentation",
            "prompt_type": "Oracle GT Box (0% padding)",
            "cls_acc_pct": None,
            "tumor_recall_pct": None,
            "specificity_pct": None,
            "mask_dice_pct": _r2(huy_lora_ora["dice"]["mean"] * 100.0),
            "mask_iou_pct": _r2(huy_lora_ora["iou"]["mean"] * 100.0),
            "hd95_px": _r2(huy_lora_ora["hd95_pixels"]["mean"]),
            "hd95_unit": "px (ảnh crop gốc)",
            "note": f"Tăng +{(huy_lora_ora['dice']['mean']-ds2_m['overall']['sam_oracle']['dice'])*100:.2f}% vs SAM gốc và +{(huy_lora_ora['dice']['mean']-huy_pre_ora['dice']['mean'])*100:.2f}% vs MedSAM; giảm 49,1% HD95",
            "source_file": "reports/tuan4/medsam_lora_huy/results/evaluation_summary.json",
        },
        {
            "dataset": "DS2: indk214",
            "method_group": "3b. ViTSAM + LoRA (E2E)",
            "variant": "End-to-End Tự động 100% (ViT-LoRA + MedSAM-LoRA, Tuần 5)",
            "eval_scope": "1.361 test (1.032 cls + 329 seg)",
            "prompt_type": "Tự động 100% (ViTDetBoxHead, τ=0.40)",
            "cls_acc_pct": _r2(ds2_w5["classification_argmax"]["accuracy"] * 100.0),
            "tumor_recall_pct": _r2(ds2_w5["detection_all"]["recall"] * 100.0),
            "specificity_pct": _r2(ds2_w5["detection_all"]["specificity"] * 100.0),
            "mask_dice_pct": _r2(ds2_w5["segmentation"]["dice_final"]["mean"] * 100.0),
            "mask_iou_pct": _r2(ds2_w5["segmentation"]["iou_final"]["mean"] * 100.0),
            "hd95_px": _r2(huy_lora_auto["hd95_pixels"]["mean"]),
            "hd95_unit": "px (ảnh crop gốc)",
            "note": f"Tuần 4 Auto-Box trên ảnh crop: Dice={huy_lora_auto['dice']['mean']*100:.2f}%, IoU={huy_lora_auto['iou']['mean']*100:.2f}%; Median E2E Dice={ds2_w5['segmentation']['dice_final']['median']*100:.2f}%; Box IoU={ds2_w5['segmentation']['box_iou']['mean']*100:.2f}%",
            "source_file": "reports/tuan5/huy_ds12/results/ds2_summary.json; reports/tuan4/medsam_lora_huy/results/evaluation_summary.json",
        },
        # DS3 BRISC 2025
        {
            "dataset": "DS3: BRISC 2025",
            "method_group": "1. SAM gốc",
            "variant": "Everything Mode (Không Prompt)",
            "eval_scope": "25 ảnh BRISC (18 ảnh có GT mask)",
            "prompt_type": "Không Prompt (Lưới 32x32)",
            "cls_acc_pct": None,
            "tumor_recall_pct": None,
            "specificity_pct": None,
            "mask_dice_pct": _r2(se_best_dice),
            "mask_iou_pct": None,
            "hd95_px": None,
            "hd95_unit": "-",
            "note": f"{se_nontumor_pct:.2f}% mask nằm ngoài u (viền sọ/não thất/nhu mô lành); ngay cả mask khớp nhất cũng chỉ đạt {se_best_dice:.2f}% Dice",
            "source_file": "reports/tuan2/brisc2025/sam_everything/sam_everything_stats.json",
        },
        {
            "dataset": "DS3: BRISC 2025",
            "method_group": "2. MedSAM",
            "variant": "Zero-shot Oracle GT Box (Toàn tập Test)",
            "eval_scope": "719 test segmentation",
            "prompt_type": "Oracle GT Box (Thủ công)",
            "cls_acc_pct": None,
            "tumor_recall_pct": None,
            "specificity_pct": None,
            "mask_dice_pct": _r2(ds3_w4_zs["Dice Mean (%)"]),
            "mask_iou_pct": _r2(_iou_pct(ds3_w4_zs)),
            "hd95_px": _r2(ds3_w4_zs["HD95 Mean (px)"]),
            "hd95_unit": "px (@1024)",
            "note": f"Tập con 50 lát Tuần 2 đạt {src['w2_brisc_medsam_50']['mean_dice']*100:.2f}% Dice",
            "source_file": "reports/tuan4/medsam_lora_hai/week4_hai_summary.json",
        },
        {
            "dataset": "DS3: BRISC 2025",
            "method_group": "3a. ViTSAM + LoRA (Oracle)",
            "variant": "MedSAM-LoRA (r=8) + Oracle GT Box (Cận trên, Tuần 4)",
            "eval_scope": "719 test segmentation",
            "prompt_type": "Oracle GT Box (Box-only)",
            "cls_acc_pct": None,
            "tumor_recall_pct": None,
            "specificity_pct": None,
            "mask_dice_pct": _r2(ds3_w4_lora["Dice Mean (%)"]),
            "mask_iou_pct": _r2(_iou_pct(ds3_w4_lora)),
            "hd95_px": _r2(ds3_w4_lora["HD95 Mean (px)"]),
            "hd95_unit": "px (@1024)",
            "note": f"Tăng +{ds3_p['overall']['paired_dice']['delta_mean']:.2f}% Dice, giảm 41,9% HD95; nhiễu hộp ±15px vẫn giữ {ds3_w4_jit['Dice Mean (%)']:.2f}% Dice",
            "source_file": "reports/tuan4/medsam_lora_hai/week4_hai_summary.json",
        },
        {
            "dataset": "DS3: BRISC 2025",
            "method_group": "3b. ViTSAM + LoRA (E2E)",
            "variant": "End-to-End Tự động 100% (Box Mode, All Tumor, Tuần 5)",
            "eval_scope": "900 test (719 có u + 181 không u)",
            "prompt_type": "Tự động 100% (ViTDetBoxHead, Box, τ=0.35)",
            "cls_acc_pct": _r2(ds3_w5["classification"]["accuracy"] * 100.0),
            "tumor_recall_pct": _r2(ds3_w5["detection_active"]["recall"] * 100.0),
            "specificity_pct": _r2(ds3_w5["detection_active"]["specificity"] * 100.0),
            "mask_dice_pct": _r2(ds3_w5_box["all_tumor_slices"]["postprocess"]["dice"]["mean"] * 100.0),
            "mask_iou_pct": _r2(ds3_w5_box["all_tumor_slices"]["postprocess"]["iou"]["mean"] * 100.0),
            "hd95_px": _r2(ds3_w5_box["all_tumor_slices"]["postprocess"]["hd95"]["mean"]),
            "hd95_unit": "px (@1024)",
            "note": f"Nhóm TP (716/719): Dice={ds3_w5_box['detected_tp_slices']['postprocess']['dice']['mean']*100:.2f}%, IoU={ds3_w5_box['detected_tp_slices']['postprocess']['iou']['mean']*100:.2f}%; HD95 E2E ({ds3_w5_box['all_tumor_slices']['postprocess']['hd95']['mean']:.2f}px) thấp hơn cả MedSAM Oracle ({ds3_w4_zs['HD95 Mean (px)']:.2f}px)",
            "source_file": "reports/tuan5/hai/e2e_brisc2025_summary.json",
        },
        # DS4 BraTS2020
        {
            "dataset": "DS4: BraTS2020",
            "method_group": "1. SAM gốc",
            "variant": "Zero-shot Oracle GT Box (Case-level Val)",
            "eval_scope": "55 ca val (3.313 lát có u)",
            "prompt_type": "Oracle GT Box (Thủ công)",
            "cls_acc_pct": None,
            "tumor_recall_pct": None,
            "specificity_pct": None,
            "mask_dice_pct": _r2(w2_ds4_sam_case_d),
            "mask_iou_pct": _r2(w2_ds4_sam_case_i),
            "hd95_px": None,
            "hd95_unit": "-",
            "note": f"Slice-level Dice={_find_w2_metric(src['w2_summary'], 'ds4', 'SAM', 'DICE', 'slice_mean')*100:.2f}%; trên cùng 55 ca val MedSAM đạt {w2_ds4_med_val_d:.2f}% (p=0,669)",
            "source_file": "reports/tuan2/week2/summary_table.csv",
        },
        {
            "dataset": "DS4: BraTS2020",
            "method_group": "2. MedSAM",
            "variant": "Zero-shot Oracle GT Box (Case-level Test)",
            "eval_scope": "55 ca test (3.373 lát có u)",
            "prompt_type": "Oracle GT Box (Thủ công)",
            "cls_acc_pct": None,
            "tumor_recall_pct": None,
            "specificity_pct": None,
            "mask_dice_pct": _r2(ds4_w4_c["dice"]["zeroshot_mean"] * 100.0),
            "mask_iou_pct": _r2(ds4_w4_c["iou"]["zeroshot_mean"] * 100.0),
            "hd95_px": _r2(ds4_w4_c["hd95"]["zeroshot_mean"]),
            "hd95_unit": "px (@1024)",
            "note": f"Slice-level: Dice={ds4_w4_s['dice']['zeroshot_mean']*100:.2f}%, IoU={ds4_w4_s['iou']['zeroshot_mean']*100:.2f}%, HD95={ds4_w4_s['hd95']['zeroshot_mean']:.2f}px",
            "source_file": "reports/tuan4/medsam_lora_bao/comparison_week2_vs_week4.json",
        },
        {
            "dataset": "DS4: BraTS2020",
            "method_group": "3a. ViTSAM + LoRA (Oracle)",
            "variant": "MedSAM-LoRA (r=8) + Oracle GT Box (Cận trên, Case-level, Tuần 4)",
            "eval_scope": "55 ca test (3.373 lát có u)",
            "prompt_type": "Oracle GT Box (Thủ công)",
            "cls_acc_pct": None,
            "tumor_recall_pct": None,
            "specificity_pct": None,
            "mask_dice_pct": _r2(ds4_w4_c["dice"]["lora_mean"] * 100.0),
            "mask_iou_pct": _r2(ds4_w4_c["iou"]["lora_mean"] * 100.0),
            "hd95_px": _r2(ds4_w4_c["hd95"]["lora_mean"]),
            "hd95_unit": "px (@1024)",
            "note": f"Tăng +{ds4_w4_c['dice']['delta_mean']*100:.2f}% Dice (thắng 55/55 ca, p=1,11e-10), giảm {abs(ds4_w4_c['hd95']['delta_mean']):.2f}px (-46,8%) HD95",
            "source_file": "reports/tuan4/medsam_lora_bao/comparison_week2_vs_week4.json",
        },
        {
            "dataset": "DS4: BraTS2020",
            "method_group": "3b. ViTSAM + LoRA (E2E TP)",
            "variant": "End-to-End Tự động 100% — Detected TP (Case-level, Tuần 5)",
            "eval_scope": "6.175 test (3.184 TP / 55 ca)",
            "prompt_type": "Tự động 100% (ViTDetBoxHead, Box, τ=0.35)",
            "cls_acc_pct": _r2(ds4_w5["stage1_detection"]["accuracy"] * 100.0),
            "tumor_recall_pct": _r2(ds4_w5["stage1_detection"]["recall"] * 100.0),
            "specificity_pct": _r2(ds4_w5["stage1_detection"]["specificity"] * 100.0),
            "mask_dice_pct": _r2(ds4_w5["case_level_detected_tp"]["post_dice"]["mean"] * 100.0),
            "mask_iou_pct": _r2(ds4_w5["case_level_detected_tp"]["post_iou"]["mean"] * 100.0),
            "hd95_px": _r2(ds4_w5["case_level_detected_tp"]["post_hd95_1024"]["mean"]),
            "hd95_unit": "px (@1024; 10,00 mm @240)",
            "note": f"Vượt MedSAM Zero-shot Oracle Box (+{(ds4_w5['case_level_detected_tp']['post_dice']['mean']-ds4_w4_c['dice']['zeroshot_mean'])*100:.2f}% Dice) dù tự động hoàn toàn; phát hiện 55/55 ca (100%)",
            "source_file": "reports/tuan5/bao/e2e_brats2020_summary.json",
        },
        {
            "dataset": "DS4: BraTS2020",
            "method_group": "3b. ViTSAM + LoRA (E2E All)",
            "variant": "End-to-End Tự động 100% — All Tumor có phạt FN (Case-level, Tuần 5)",
            "eval_scope": "6.175 test (3.373 có u + 2.802 lành / 55 ca)",
            "prompt_type": "Tự động 100% (ViTDetBoxHead, Box, τ=0.35)",
            "cls_acc_pct": _r2(ds4_w5["stage1_detection"]["accuracy"] * 100.0),
            "tumor_recall_pct": _r2(ds4_w5["stage1_detection"]["recall"] * 100.0),
            "specificity_pct": _r2(ds4_w5["stage1_detection"]["specificity"] * 100.0),
            "mask_dice_pct": _r2(ds4_w5["case_level_all_tumor"]["post_dice"]["mean"] * 100.0),
            "mask_iou_pct": _r2(ds4_w5["case_level_all_tumor"]["post_iou"]["mean"] * 100.0),
            "hd95_px": _r2(ds4_w5["case_level_all_tumor"]["post_hd95_1024"]["mean"]),
            "hd95_unit": "px (@1024; 10,06 mm @240)",
            "note": f"Tính cả 189 lát FN=0 vẫn vượt MedSAM Zero-shot Oracle (+{(ds4_w5['case_level_all_tumor']['post_dice']['mean']-ds4_w4_c['dice']['zeroshot_mean'])*100:.2f}% Dice); ROC-AUC={ds4_w5['stage1_detection']['auc']:.4f}",
            "source_file": "reports/tuan5/bao/e2e_brats2020_summary.json",
        },
    ]

    # ------------------------------------------------------------------
    # BẢNG 2: Đối sánh theo từng nhóm khối u (Glioma, Meningioma, Pituitary, BraTS WT)
    # ------------------------------------------------------------------
    table2: List[Dict[str, Any]] = []
    # DS2 per-class (matched 329 test)
    for cls, label in (("glioma", "Glioma"), ("meningioma", "Meningioma"), ("pituitary", "Pituitary")):
        m = ds2_m["per_class"][cls]
        e2e_c = ds2_w5["segmentation_by_class"][cls]
        w4_auto_c = _find_huy_group(src["w4_huy_eval"], "lora", "test", "auto", 0.0)["per_class"][cls]
        table2.append({
            "dataset": "DS2: indk214 (329 test)",
            "tumor_class": label,
            "n_test": m["n"],
            "sam_dice_pct": _r2(m["sam_oracle"]["dice"] * 100.0),
            "medsam_oracle_dice_pct": _r2(m["medsam_oracle"]["dice"] * 100.0),
            "medsam_oracle_hd95_px": _r2(m["medsam_oracle"]["hd95"]),
            "lora_oracle_dice_pct": _r2(m["lora_oracle"]["dice"] * 100.0),
            "lora_oracle_iou_pct": _r2(m["lora_oracle"]["iou"] * 100.0),
            "lora_oracle_hd95_px": _r2(m["lora_oracle"]["hd95"]),
            "delta_lora_vs_medsam_oracle_dice": _r2((m["lora_oracle"]["dice"] - m["medsam_oracle"]["dice"]) * 100.0),
            "lora_e2e_dice_pct": _r2(e2e_c["dice_final"]["mean"] * 100.0),
            "lora_e2e_iou_pct": _r2(e2e_c["iou_final"]["mean"] * 100.0),
            "lora_e2e_hd95_px": _r2(w4_auto_c["hd95_pixels"]["mean"]),
            "localization_gap_dice_pct": _r2((m["lora_oracle"]["dice"] - e2e_c["dice_final"]["mean"]) * 100.0),
        })

    # DS3 per-class (719 test) + SAM Everything 18-GT subset reference
    se_by_cls: Dict[str, float] = {}
    for cls in ("glioma", "meningioma", "pituitary"):
        sub = [r for r in src["w2_sam_everything_csv"] if r["class"].lower() == cls and r["best_tumor_dice"] != ""]
        se_by_cls[cls] = float(np.mean([float(r["best_tumor_dice"]) for r in sub])) * 100.0

    for cls, label in (("glioma", "Glioma"), ("meningioma", "Meningioma"), ("pituitary", "Pituitary")):
        p = ds3_p["per_class"][cls]
        e2e_c = ds3_w5_box["per_class"][cls]["all_slices"]
        table2.append({
            "dataset": "DS3: BRISC 2025 (719 test)",
            "tumor_class": label,
            "n_test": p["n"],
            "sam_dice_pct": _r2(se_by_cls[cls]),  # Everything Mode n=6/lớp (ghi chú rõ trong báo cáo)
            "medsam_oracle_dice_pct": _r2(p["zs_dice"]),
            "medsam_oracle_hd95_px": _r2(p["zs_hd95"]),
            "lora_oracle_dice_pct": _r2(p["lora_dice"]),
            "lora_oracle_iou_pct": _r2(p["lora_iou"]),
            "lora_oracle_hd95_px": _r2(p["lora_hd95"]),
            "delta_lora_vs_medsam_oracle_dice": _r2(p["lora_dice"] - p["zs_dice"]),
            "lora_e2e_dice_pct": _r2(e2e_c["dice"]["mean"] * 100.0),
            "lora_e2e_iou_pct": _r2(e2e_c["iou"]["mean"] * 100.0),
            "lora_e2e_hd95_px": _r2(e2e_c["hd95"]["mean"]),
            "localization_gap_dice_pct": _r2(p["lora_dice"] - e2e_c["dice"]["mean"] * 100.0),
        })

    # DS4 Glioma Whole Tumor (55 test cases)
    table2.append({
        "dataset": "DS4: BraTS2020 (55 ca test)",
        "tumor_class": "Glioma Whole Tumor (Đa xung)",
        "n_test": 55,
        "sam_dice_pct": _r2(w2_ds4_sam_case_d),
        "medsam_oracle_dice_pct": _r2(ds4_w4_c["dice"]["zeroshot_mean"] * 100.0),
        "medsam_oracle_hd95_px": _r2(ds4_w4_c["hd95"]["zeroshot_mean"]),
        "lora_oracle_dice_pct": _r2(ds4_w4_c["dice"]["lora_mean"] * 100.0),
        "lora_oracle_iou_pct": _r2(ds4_w4_c["iou"]["lora_mean"] * 100.0),
        "lora_oracle_hd95_px": _r2(ds4_w4_c["hd95"]["lora_mean"]),
        "delta_lora_vs_medsam_oracle_dice": _r2(ds4_w4_c["dice"]["delta_mean"] * 100.0),
        "lora_e2e_dice_pct": _r2(ds4_w5["case_level_detected_tp"]["post_dice"]["mean"] * 100.0),
        "lora_e2e_iou_pct": _r2(ds4_w5["case_level_detected_tp"]["post_iou"]["mean"] * 100.0),
        "lora_e2e_hd95_px": _r2(ds4_w5["case_level_detected_tp"]["post_hd95_1024"]["mean"]),
        "localization_gap_dice_pct": _r2(
            (ds4_w4_c["dice"]["lora_mean"] - ds4_w5["case_level_detected_tp"]["post_dice"]["mean"]) * 100.0
        ),
    })

    # ------------------------------------------------------------------
    # BẢNG 3: Kiểm định thống kê ghép cặp & Mức cải thiện trực tiếp (Paired Deltas)
    # ------------------------------------------------------------------
    ds2_p_sam = ds2_m["overall"]["paired_lora_vs_sam_oracle_dice"]
    ds2_p_med_d = ds2_m["overall"]["paired_lora_vs_medsam_oracle_dice"]
    ds2_p_med_h = ds2_m["overall"]["paired_lora_vs_medsam_oracle_hd95"]
    ds2_p_auto_d = ds2_m["overall"]["paired_lora_vs_medsam_auto_dice"]
    ds2_p_auto_h = ds2_m["overall"]["paired_lora_vs_medsam_auto_hd95"]
    ds3_p_d = ds3_p["overall"]["paired_dice"]
    ds3_p_h = ds3_p["overall"]["paired_hd95"]

    table3: List[Dict[str, Any]] = [
        {
            "dataset": "DS2: indk214",
            "comparison": "ViTSAM+LoRA (Oracle) vs SAM gốc (Oracle)",
            "metric": "Mask Dice (%)",
            "n_paired": ds2_p_sam["n"],
            "baseline_mean": _r2(ds2_p_sam["mean_a"]),
            "proposed_mean": _r2(ds2_p_sam["mean_b"]),
            "delta_mean": _r2(ds2_p_sam["delta_mean"]),
            "win_rate_pct": ds2_p_sam["win_rate_pct"],
            "wilcoxon_p": f"{ds2_p_sam['wilcoxon_p']:.2e}",
        },
        {
            "dataset": "DS2: indk214",
            "comparison": "ViTSAM+LoRA (Oracle) vs MedSAM Zero-shot (Oracle)",
            "metric": "Mask Dice (%)",
            "n_paired": ds2_p_med_d["n"],
            "baseline_mean": _r2(ds2_p_med_d["mean_a"]),
            "proposed_mean": _r2(ds2_p_med_d["mean_b"]),
            "delta_mean": _r2(ds2_p_med_d["delta_mean"]),
            "win_rate_pct": ds2_p_med_d["win_rate_pct"],
            "wilcoxon_p": f"{ds2_p_med_d['wilcoxon_p']:.2e}",
        },
        {
            "dataset": "DS2: indk214",
            "comparison": "ViTSAM+LoRA (Oracle) vs MedSAM Zero-shot (Oracle)",
            "metric": "HD95 (px, thấp hơn tốt hơn)",
            "n_paired": ds2_p_med_h["n"],
            "baseline_mean": _r2(ds2_p_med_h["mean_a"]),
            "proposed_mean": _r2(ds2_p_med_h["mean_b"]),
            "delta_mean": _r2(ds2_p_med_h["delta_mean"]),
            "win_rate_pct": ds2_p_med_h["win_rate_pct"],
            "wilcoxon_p": f"{ds2_p_med_h['wilcoxon_p']:.2e}",
        },
        {
            "dataset": "DS2: indk214",
            "comparison": "ViTSAM+LoRA (Auto-Box) vs MedSAM Zero-shot (Auto-Box)",
            "metric": "Mask Dice (%)",
            "n_paired": ds2_p_auto_d["n"],
            "baseline_mean": _r2(ds2_p_auto_d["mean_a"]),
            "proposed_mean": _r2(ds2_p_auto_d["mean_b"]),
            "delta_mean": _r2(ds2_p_auto_d["delta_mean"]),
            "win_rate_pct": ds2_p_auto_d["win_rate_pct"],
            "wilcoxon_p": f"{ds2_p_auto_d['wilcoxon_p']:.2e}",
        },
        {
            "dataset": "DS2: indk214",
            "comparison": "ViTSAM+LoRA (Auto-Box) vs MedSAM Zero-shot (Auto-Box)",
            "metric": "HD95 (px, thấp hơn tốt hơn)",
            "n_paired": ds2_p_auto_h["n"],
            "baseline_mean": _r2(ds2_p_auto_h["mean_a"]),
            "proposed_mean": _r2(ds2_p_auto_h["mean_b"]),
            "delta_mean": _r2(ds2_p_auto_h["delta_mean"]),
            "win_rate_pct": ds2_p_auto_h["win_rate_pct"],
            "wilcoxon_p": f"{ds2_p_auto_h['wilcoxon_p']:.2e}",
        },
        {
            "dataset": "DS3: BRISC 2025",
            "comparison": "ViTSAM+LoRA (Oracle) vs MedSAM Zero-shot (Oracle)",
            "metric": "Mask Dice (%)",
            "n_paired": ds3_p_d["n"],
            "baseline_mean": _r2(ds3_p_d["mean_a"]),
            "proposed_mean": _r2(ds3_p_d["mean_b"]),
            "delta_mean": _r2(ds3_p_d["delta_mean"]),
            "win_rate_pct": ds3_p_d["win_rate_pct"],
            "wilcoxon_p": f"{ds3_p_d['wilcoxon_p']:.2e}",
        },
        {
            "dataset": "DS3: BRISC 2025",
            "comparison": "ViTSAM+LoRA (Oracle) vs MedSAM Zero-shot (Oracle)",
            "metric": "HD95 (px @1024, thấp hơn tốt hơn)",
            "n_paired": ds3_p_h["n"],
            "baseline_mean": _r2(ds3_p_h["mean_a"]),
            "proposed_mean": _r2(ds3_p_h["mean_b"]),
            "delta_mean": _r2(ds3_p_h["delta_mean"]),
            "win_rate_pct": ds3_p_h["win_rate_pct"],
            "wilcoxon_p": f"{ds3_p_h['wilcoxon_p']:.2e}",
        },
        {
            "dataset": "DS4: BraTS2020 (Case-level)",
            "comparison": "ViTSAM+LoRA (Oracle) vs MedSAM Zero-shot (Oracle)",
            "metric": "Mask Dice (%)",
            "n_paired": ds4_w4_c["dice"]["n_valid"],
            "baseline_mean": _r2(ds4_w4_c["dice"]["zeroshot_mean"] * 100.0),
            "proposed_mean": _r2(ds4_w4_c["dice"]["lora_mean"] * 100.0),
            "delta_mean": _r2(ds4_w4_c["dice"]["delta_mean"] * 100.0),
            "win_rate_pct": _r2(ds4_w4_c["dice"]["win_rate"] * 100.0),
            "wilcoxon_p": f"{ds4_w4_c['dice']['wilcoxon_p']:.2e}",
        },
        {
            "dataset": "DS4: BraTS2020 (Case-level)",
            "comparison": "ViTSAM+LoRA (Oracle) vs MedSAM Zero-shot (Oracle)",
            "metric": "HD95 (px @1024, thấp hơn tốt hơn)",
            "n_paired": ds4_w4_c["hd95"]["n_valid"],
            "baseline_mean": _r2(ds4_w4_c["hd95"]["zeroshot_mean"]),
            "proposed_mean": _r2(ds4_w4_c["hd95"]["lora_mean"]),
            "delta_mean": _r2(ds4_w4_c["hd95"]["delta_mean"]),
            "win_rate_pct": _r2(ds4_w4_c["hd95"]["win_rate"] * 100.0),
            "wilcoxon_p": f"{ds4_w4_c['hd95']['wilcoxon_p']:.2e}",
        },
    ]

    # ------------------------------------------------------------------
    # BẢNG 4: Sàng lọc khối u & Kiểm soát Dương tính giả (Early Exit vs Không có cổng lọc)
    # ------------------------------------------------------------------
    fp_brisc = next(x for x in src["w5_hai_fp"] if x["dataset"] == "BRISC2025_Test")
    fp_ds2_test = next(x for x in src["w5_hai_fp"] if x["dataset"] == "Indk214_DS2_Test")
    fp_ds2_all = next(x for x in src["w5_hai_fp"] if x["dataset"] == "Indk214_DS2_All")
    fp_brisc_035 = next(t for t in fp_brisc["threshold_sweep"] if abs(t["threshold"] - 0.35) < 1e-6)
    fp_ds2_all_035 = next(t for t in fp_ds2_all["threshold_sweep"] if abs(t["threshold"] - 0.35) < 1e-6)
    fp_ds2_all_050 = next(t for t in fp_ds2_all["threshold_sweep"] if abs(t["threshold"] - 0.50) < 1e-6)
    ds4_fp = ds4_w5["healthy_false_positive_analysis"]

    table4: List[Dict[str, Any]] = [
        {
            "dataset": "DS1 + DS3 (Không Prompt)",
            "method_and_gate": "SAM gốc (Everything Mode — không sàng lọc)",
            "n_total_or_healthy": "50 ảnh (18 GT)",
            "tumor_recall_pct": None,
            "specificity_pct": _r2(100.0 - se_nontumor_pct),
            "fpr_pct": _r2(se_nontumor_pct),
            "early_exit_rate_pct": 0.0,
            "note": "89,77% mask sinh ra nằm trên xương sọ, não thất và nhu mô não lành",
        },
        {
            "dataset": "DS3: BRISC 2025 (no_tumor)",
            "method_and_gate": "MedSAM / Pipeline tắt Early Exit (No Gate, τ=0.0)",
            "n_total_or_healthy": f"{fp_brisc['no_gate_baseline']['n_tested']} ảnh lành",
            "tumor_recall_pct": None,
            "specificity_pct": 0.0,
            "fpr_pct": _r2(fp_brisc["no_gate_baseline"]["fpr_no_gate_pct"]),
            "early_exit_rate_pct": 0.0,
            "note": f"50/50 ảnh lành sinh mask giả (TB {fp_brisc['no_gate_baseline']['post_mean_px']:.1f} px; độ trễ {fp_brisc['no_gate_baseline']['mean_latency_ms']:.1f} ms)",
        },
        {
            "dataset": "DS2: indk214 (no_tumor)",
            "method_and_gate": "MedSAM / Pipeline tắt Early Exit (No Gate, τ=0.0)",
            "n_total_or_healthy": f"{fp_ds2_test['no_gate_baseline']['n_tested']} ảnh lành",
            "tumor_recall_pct": None,
            "specificity_pct": 0.0,
            "fpr_pct": _r2(fp_ds2_test["no_gate_baseline"]["fpr_no_gate_pct"]),
            "early_exit_rate_pct": 0.0,
            "note": f"50/50 ảnh lành sinh mask giả (TB {fp_ds2_test['no_gate_baseline']['post_mean_px']:.1f} px; độ trễ {fp_ds2_test['no_gate_baseline']['mean_latency_ms']:.1f} ms)",
        },
        {
            "dataset": "DS1: Navoneel (253 ảnh)",
            "method_and_gate": "ViTSAM + LoRA + Early Exit (5-Fold OOF)",
            "n_total_or_healthy": f"253 ({ds1_det['tn'] + ds1_det['fp']} lành)",
            "tumor_recall_pct": _r2(ds1_det["recall"] * 100.0),
            "specificity_pct": _r2(ds1_det["specificity"] * 100.0),
            "fpr_pct": _r2((1.0 - ds1_det["specificity"]) * 100.0),
            "early_exit_rate_pct": _r2(ds1_det["early_exit"] / ds1_det["n"] * 100.0),
            "note": f"Ngắt sớm {ds1_det['early_exit']}/{ds1_det['n']} ảnh; TN={ds1_det['tn']}/98, FP={ds1_det['fp']}, FN={ds1_det['fn']}/155",
        },
        {
            "dataset": "DS2: indk214 (1.361 test)",
            "method_and_gate": "ViTSAM + LoRA + Early Exit (τ=0.40, in-domain)",
            "n_total_or_healthy": f"1.361 ({ds2_w5['detection_all']['tn'] + ds2_w5['detection_all']['fp']} lành)",
            "tumor_recall_pct": _r2(ds2_w5["detection_all"]["recall"] * 100.0),
            "specificity_pct": _r2(ds2_w5["detection_all"]["specificity"] * 100.0),
            "fpr_pct": _r2((1.0 - ds2_w5["detection_all"]["specificity"]) * 100.0),
            "early_exit_rate_pct": _r2(ds2_w5["detection_all"]["early_exit"] / ds2_w5["detection_all"]["n"] * 100.0),
            "note": f"Chỉ 3/285 ảnh lành báo giả (FPR=1,05%); kiểm tra chéo ngoài miền 2.000 ảnh lành DS2 bằng model DS3 đạt FPR={fp_ds2_all_035['fpr_stage1_pct']:.2f}% (τ=0.35) / {fp_ds2_all_050['fpr_stage1_pct']:.2f}% (τ=0.50)",
        },
        {
            "dataset": "DS3: BRISC 2025 (900 test)",
            "method_and_gate": "ViTSAM + LoRA + Early Exit (τ=0.35)",
            "n_total_or_healthy": f"900 ({fp_brisc_035['n_no_tumor']} lành)",
            "tumor_recall_pct": _r2(ds3_w5["detection_active"]["recall"] * 100.0),
            "specificity_pct": _r2(fp_brisc_035["specificity_pct"]),
            "fpr_pct": _r2(fp_brisc_035["fpr_stage1_pct"]),
            "early_exit_rate_pct": _r2((fp_brisc_035["tn_early_exit"] + ds3_w5["detection_active"]["fn"]) / ds3_w5["n_total"] * 100.0),
            "note": f"Ngắt sớm đúng 178/181 ảnh lành (độ trễ TB {fp_brisc_035['mean_latency_ms']:.1f} ms — nhanh gấp 14× so với No Gate)",
        },
        {
            "dataset": "DS4: BraTS2020 (6.175 test)",
            "method_and_gate": "ViTSAM + LoRA + Early Exit (τ=0.35)",
            "n_total_or_healthy": f"6.175 ({ds4_fp['n_healthy']} lành)",
            "tumor_recall_pct": _r2(ds4_w5["stage1_detection"]["recall"] * 100.0),
            "specificity_pct": _r2(ds4_fp["specificity"] * 100.0),
            "fpr_pct": _r2(ds4_fp["fp_nonempty_rate"] * 100.0),
            "early_exit_rate_pct": _r2(ds4_w5["stage1_detection"]["early_exit_rate_all"] * 100.0),
            "note": f"Loại sớm 2.909/6.175 lát (47,11% toàn tập) trước Stage 2; chỉ 82/2.802 lát lành báo giả (diện tích TB {ds4_fp['fp_mean_area_px']:.1f} px)",
        },
    ]

    # ------------------------------------------------------------------
    # BẢNG 5: So sánh Tham số, Dung lượng Adapter & Hiệu năng Phần cứng (FP32 vs FP16)
    # ------------------------------------------------------------------
    p_rows = {r["component"]: r for r in src["w5_bao_params"]["rows"]}
    p_s1 = p_rows["Stage 1: ViT-LoRA (r=8) + ViTDetBoxHead"]
    p_s2 = p_rows["Stage 2: MedSAM-LoRA (r=8) + MaskDecoder"]
    p_full_unm = p_rows["Full End-to-End Pipeline (Unmerged)"]
    p_full_mrg = p_rows["Full End-to-End Pipeline (Merged LoRA Inference)"]
    sam_base_params = p_s2["total_params"] - p_s2["lora_params"]  # 93,735,472
    sam_ckpt_mb = src["w2_ds4_run_info"]["sam_ckpt"]["bytes"] / (1024 ** 2)
    medsam_ckpt_mb = src["w2_ds4_run_info"]["medsam_ckpt"]["bytes"] / (1024 ** 2)

    hw_modes = {m["mode"]: m for m in src["w5_bao_hw"]["modes"]}
    hw_fp32 = hw_modes["1. FP32 Baseline (Tumor, Unmerged)"]
    hw_amp = hw_modes["2. AMP FP16 (Tumor, Unmerged LoRA)"]
    hw_pure = hw_modes["4. Pure FP16 Weights (.half() + Merged, Tumor)"]
    hw_mix = hw_modes["5. FP16 Clinical Mix (Tumor + Early Exit)"]
    hw_ee = hw_modes["6. FP16 Early Exit Only (No Tumor Slice)"]
    hw_cache = hw_modes["7. FP16 + Embedding Cache Hit (Re-prompt)"]
    stg_map = {s["stage"]: s for s in src["w5_bao_hw"]["stage_breakdown_fp16"]}
    stage2_only_ms = stg_map["stage2_encode"]["tumor_mean_ms"] + stg_map["stage2_decode"]["tumor_mean_ms"]

    table5: List[Dict[str, Any]] = [
        {
            "method_config": "1. SAM gốc (ViT-B, Zero-shot)",
            "precision": "FP32 / FP16",
            "total_params": sam_base_params,
            "trainable_params": 0,
            "trainable_pct": 0.0,
            "storage_ckpt_mb": _r2(sam_ckpt_mb),
            "peak_vram_mb": None,
            "latency_ms_per_slice": _r2(stage2_only_ms),
            "scan_155_slices_sec": _r2(stage2_only_ms * 155 / 1000.0),
            "auto_screening_and_prompt": "Không (Thủ công Oracle Box; Everything Mode 17,82 s/ảnh)",
        },
        {
            "method_config": "2. MedSAM (ViT-B, Zero-shot)",
            "precision": "FP32 / FP16",
            "total_params": sam_base_params,
            "trainable_params": 0,
            "trainable_pct": 0.0,
            "storage_ckpt_mb": _r2(medsam_ckpt_mb),
            "peak_vram_mb": None,
            "latency_ms_per_slice": _r2(stage2_only_ms),
            "scan_155_slices_sec": _r2(stage2_only_ms * 155 / 1000.0),
            "auto_screening_and_prompt": "Không (Cùng kiến trúc ViT-B 93,74M; bắt buộc bác sĩ vẽ hộp)",
        },
        {
            "method_config": "3a. ViTSAM + LoRA — Toàn luồng FP32 Baseline (Lát có u)",
            "precision": "FP32",
            "total_params": p_full_unm["total_params"],
            "trainable_params": p_full_unm["trainable_params"],
            "trainable_pct": _r2(p_full_unm["trainable_pct"]),
            "storage_ckpt_mb": p_full_unm["adapter_ckpt_mb"],
            "peak_vram_mb": _r2(hw_fp32["peak_allocated_vram_mb"]),
            "latency_ms_per_slice": _r2(hw_fp32["mean_ms"]),
            "scan_155_slices_sec": _r2(hw_fp32["sec_per_155_vol"]),
            "auto_screening_and_prompt": "Tự động 100% (Adapter 19,73 MB = 3,07 MB S1 + 16,66 MB S2)",
        },
        {
            "method_config": "3b. ViTSAM + LoRA — AMP FP16 (Lát có u)",
            "precision": "AMP FP16",
            "total_params": p_full_unm["total_params"],
            "trainable_params": p_full_unm["trainable_params"],
            "trainable_pct": _r2(p_full_unm["trainable_pct"]),
            "storage_ckpt_mb": p_full_unm["adapter_ckpt_mb"],
            "peak_vram_mb": _r2(hw_amp["peak_allocated_vram_mb"]),
            "latency_ms_per_slice": _r2(hw_amp["mean_ms"]),
            "scan_155_slices_sec": _r2(hw_amp["sec_per_155_vol"]),
            "auto_screening_and_prompt": "Tự động 100% (Giảm 38,1% Peak VRAM vs FP32; |ΔDice|=0,0008)",
        },
        {
            "method_config": "3c. ViTSAM + LoRA — Pure FP16 (.half() + Merged LoRA, Lát có u)",
            "precision": "FP16 Weights",
            "total_params": p_full_mrg["total_params"],
            "trainable_params": p_full_unm["trainable_params"],
            "trainable_pct": _r2(p_full_unm["trainable_pct"]),
            "storage_ckpt_mb": p_full_mrg["adapter_ckpt_mb"],
            "peak_vram_mb": _r2(hw_pure["peak_allocated_vram_mb"]),
            "latency_ms_per_slice": _r2(hw_pure["mean_ms"]),
            "scan_155_slices_sec": _r2(hw_pure["sec_per_155_vol"]),
            "auto_screening_and_prompt": "Tự động 100% (Giảm 48,56% Peak VRAM, Static 381 MB, gộp LoRA 0 overhead)",
        },
        {
            "method_config": "3d. ViTSAM + LoRA — FP16 Clinical Mix (Có u + Early Exit)",
            "precision": "AMP FP16",
            "total_params": p_full_mrg["total_params"],
            "trainable_params": p_full_unm["trainable_params"],
            "trainable_pct": _r2(p_full_unm["trainable_pct"]),
            "storage_ckpt_mb": p_full_mrg["adapter_ckpt_mb"],
            "peak_vram_mb": _r2(hw_mix["peak_allocated_vram_mb"]),
            "latency_ms_per_slice": _r2(hw_mix["mean_ms"]),
            "scan_155_slices_sec": _r2(hw_mix["sec_per_155_vol"]),
            "auto_screening_and_prompt": "Tự động 100% (4,71 FPS; nhanh gấp 1,88× FP32 nhờ ngắt sớm lát lành)",
        },
        {
            "method_config": "3e. ViTSAM + LoRA — FP16 Early Exit (Chỉ lát không u)",
            "precision": "AMP FP16",
            "total_params": p_s1["total_params"],
            "trainable_params": p_s1["trainable_params"],
            "trainable_pct": _r2(p_s1["trainable_pct"]),
            "storage_ckpt_mb": p_s1["adapter_ckpt_mb"],
            "peak_vram_mb": _r2(hw_ee["peak_allocated_vram_mb"]),
            "latency_ms_per_slice": _r2(hw_ee["mean_ms"]),
            "scan_155_slices_sec": _r2(hw_ee["sec_per_155_vol"]),
            "auto_screening_and_prompt": "Ngắt sớm Stage 1 (22,45 FPS; tăng tốc 8,96× so với chạy đầy đủ FP32)",
        },
        {
            "method_config": "3f. ViTSAM + LoRA — FP16 + Embedding Cache Hit (Tái nhắc)",
            "precision": "AMP FP16",
            "total_params": p_full_mrg["total_params"],
            "trainable_params": p_full_unm["trainable_params"],
            "trainable_pct": _r2(p_full_unm["trainable_pct"]),
            "storage_ckpt_mb": p_full_mrg["adapter_ckpt_mb"],
            "peak_vram_mb": _r2(hw_cache["peak_allocated_vram_mb"]),
            "latency_ms_per_slice": _r2(hw_cache["mean_ms"]),
            "scan_155_slices_sec": _r2(hw_cache["sec_per_155_vol"]),
            "auto_screening_and_prompt": "Tương tác bác sĩ vẽ lại hộp (bỏ qua Stage 2 Image Encoder, 5,08 FPS)",
        },
    ]

    # Ghi nhận đối chiếu minh bạch với master_3methods_baseline_table.csv
    reconciliation = {
        "ds2_oracle_prompt_key_fix": {
            "issue": (
                "Đã đồng bộ khóa prompt='oracle_gt' giữa eval/audit_week6_consistency.py và "
                "reports/tuan4/medsam_lora_huy/results/evaluation_summary.json (IoU=86,34%, HD95=6,02 px; "
                "MedSAM Zero-shot Oracle HD95=11,81 px tách biệt với Auto-Box HD95=24,03 px)."
            ),
            "status": "RECONCILED",
            "verified_raw_values": {
                "mask_dice_pct": _r2(huy_lora_ora["dice"]["mean"] * 100.0),
                "mask_iou_pct": _r2(huy_lora_ora["iou"]["mean"] * 100.0),
                "hd95_px": _r2(huy_lora_ora["hd95_pixels"]["mean"]),
                "medsam_oracle_hd95_px": _r2(huy_pre_ora["hd95_pixels"]["mean"]),
                "medsam_auto_hd95_px": _r2(huy_pre_auto["hd95_pixels"]["mean"]),
            },
            "source": "reports/tuan4/medsam_lora_huy/results/evaluation_summary.json (prompt='oracle_gt', split='test', padding=0.0)",
        },
        "ds2_matched_329_vs_full_2192": {
            "sam_329_test_dice_pct": _r2(ds2_m["overall"]["sam_oracle"]["dice"] * 100.0),
            "sam_2192_all_dice_pct": _r2(w2_ds2_sam_d),
            "medsam_329_test_dice_pct": _r2(huy_pre_ora["dice"]["mean"] * 100.0),
            "medsam_2192_all_dice_pct": _r2(w2_ds2_med_d),
        },
    }

    # Phân tầng biên mờ & kích thước Tuần 2 (SAM vs MedSAM)
    blur_strata = [
        {
            "dataset": r["dataset"].upper(),
            "stratum": r["stratum"],
            "n": int(r["n"]),
            "sam_dice_pct": _r2(float(r["dice_sam"]) * 100.0),
            "medsam_dice_pct": _r2(float(r["dice_medsam"]) * 100.0),
            "delta_pct": _r2(float(r["delta"]) * 100.0),
        }
        for r in src["w2_strata_blur"]
    ]
    size_strata = [
        {
            "dataset": r["dataset"].upper(),
            "stratum": r["stratum"],
            "n": int(r["n"]),
            "sam_dice_pct": _r2(float(r["dice_sam"]) * 100.0),
            "medsam_dice_pct": _r2(float(r["dice_medsam"]) * 100.0),
            "delta_pct": _r2(float(r["delta"]) * 100.0),
        }
        for r in src["w2_strata_size"]
    ]

    return {
        "author": "Lâm Gia Bảo",
        "branch": "Lam_Gia_Bao_tuan6",
        "table1_overall": table1,
        "table2_per_class": table2,
        "table3_paired_stats": table3,
        "table4_screening_fp": table4,
        "table5_efficiency_hardware": table5,
        "box_mask_correlations": corrs,
        "week2_blur_strata": blur_strata,
        "week2_size_strata": size_strata,
        "reconciliation": reconciliation,
    }


def _set_pub_style() -> None:
    plt.rcParams.update({
        "font.size": 9.8,
        "axes.titlesize": 11.2,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def plot_fig1_overall_comparison(data: Dict[str, Any], out_png: Path) -> None:
    """Biểu đồ 1: Đối sánh Mask Dice, Mask IoU và HD95 giữa 3 phương pháp trên DS2, DS3, DS4 (+ mốc DS1)."""
    _set_pub_style()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    t1 = data["table1_overall"]

    def _get(ds: str, grp: str, col: str, var_substr: str = "") -> Optional[float]:
        for r in t1:
            if r["dataset"] == ds and r["method_group"] == grp and (not var_substr or var_substr in r["variant"]):
                return r[col]
        return None

    datasets = ["DS2: indk214", "DS3: BRISC 2025", "DS4: BraTS2020"]
    ds_labels = ["DS2: indk214\n(329 test)", "DS3: BRISC 2025\n(719 test)", "DS4: BraTS2020\n(55 ca test)"]

    sam_dice = [
        _get("DS2: indk214", "1. SAM gốc", "mask_dice_pct"),
        _get("DS3: BRISC 2025", "1. SAM gốc", "mask_dice_pct"),
        _get("DS4: BraTS2020", "1. SAM gốc", "mask_dice_pct"),
    ]
    med_dice = [
        _get("DS2: indk214", "2. MedSAM", "mask_dice_pct", "Oracle"),
        _get("DS3: BRISC 2025", "2. MedSAM", "mask_dice_pct", "Oracle"),
        _get("DS4: BraTS2020", "2. MedSAM", "mask_dice_pct", "Oracle"),
    ]
    e2e_dice = [
        _get("DS2: indk214", "3b. ViTSAM + LoRA (E2E)", "mask_dice_pct"),
        _get("DS3: BRISC 2025", "3b. ViTSAM + LoRA (E2E)", "mask_dice_pct"),
        _get("DS4: BraTS2020", "3b. ViTSAM + LoRA (E2E TP)", "mask_dice_pct"),
    ]
    ora_dice = [
        _get("DS2: indk214", "3a. ViTSAM + LoRA (Oracle)", "mask_dice_pct"),
        _get("DS3: BRISC 2025", "3a. ViTSAM + LoRA (Oracle)", "mask_dice_pct"),
        _get("DS4: BraTS2020", "3a. ViTSAM + LoRA (Oracle)", "mask_dice_pct"),
    ]
    ds4_all_dice = _get("DS4: BraTS2020", "3b. ViTSAM + LoRA (E2E All)", "mask_dice_pct")

    sam_iou = [
        _get("DS2: indk214", "1. SAM gốc", "mask_iou_pct"),
        0.0,  # SAM Everything trên DS3 không đo IoU chuẩn
        _get("DS4: BraTS2020", "1. SAM gốc", "mask_iou_pct"),
    ]
    med_iou = [
        _get("DS2: indk214", "2. MedSAM", "mask_iou_pct", "Oracle"),
        _get("DS3: BRISC 2025", "2. MedSAM", "mask_iou_pct", "Oracle"),
        _get("DS4: BraTS2020", "2. MedSAM", "mask_iou_pct", "Oracle"),
    ]
    e2e_iou = [
        _get("DS2: indk214", "3b. ViTSAM + LoRA (E2E)", "mask_iou_pct"),
        _get("DS3: BRISC 2025", "3b. ViTSAM + LoRA (E2E)", "mask_iou_pct"),
        _get("DS4: BraTS2020", "3b. ViTSAM + LoRA (E2E TP)", "mask_iou_pct"),
    ]
    ora_iou = [
        _get("DS2: indk214", "3a. ViTSAM + LoRA (Oracle)", "mask_iou_pct"),
        _get("DS3: BRISC 2025", "3a. ViTSAM + LoRA (Oracle)", "mask_iou_pct"),
        _get("DS4: BraTS2020", "3a. ViTSAM + LoRA (Oracle)", "mask_iou_pct"),
    ]

    med_hd = [
        _get("DS2: indk214", "2. MedSAM", "hd95_px", "Oracle"),
        _get("DS3: BRISC 2025", "2. MedSAM", "hd95_px", "Oracle"),
        _get("DS4: BraTS2020", "2. MedSAM", "hd95_px", "Oracle"),
    ]
    ora_hd = [
        _get("DS2: indk214", "3a. ViTSAM + LoRA (Oracle)", "hd95_px"),
        _get("DS3: BRISC 2025", "3a. ViTSAM + LoRA (Oracle)", "hd95_px"),
        _get("DS4: BraTS2020", "3a. ViTSAM + LoRA (Oracle)", "hd95_px"),
    ]
    e2e_hd = [
        _get("DS2: indk214", "3b. ViTSAM + LoRA (E2E)", "hd95_px"),
        _get("DS3: BRISC 2025", "3b. ViTSAM + LoRA (E2E)", "hd95_px"),
        _get("DS4: BraTS2020", "3b. ViTSAM + LoRA (E2E TP)", "hd95_px"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8), dpi=220)
    fig.suptitle(
        "Đối sánh định lượng 3 phương pháp: SAM gốc, MedSAM và ViTSAM+LoRA",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    c_sam, c_med, c_e2e, c_ora = "#7f8c8d", "#d97706", "#1d4ed8", "#15803d"
    x = np.arange(len(datasets))
    w = 0.19

    # Panel A: Mask Dice
    ax = axes[0]
    b1 = ax.bar(x - 1.5 * w, sam_dice, w, label="SAM gốc (Zero-shot)", color=c_sam)
    b2 = ax.bar(x - 0.5 * w, med_dice, w, label="MedSAM (Zero-shot Oracle)", color=c_med)
    b3 = ax.bar(x + 0.5 * w, e2e_dice, w, label="ViTSAM+LoRA (End-to-End 100% Auto)", color=c_e2e)
    b4 = ax.bar(x + 1.5 * w, ora_dice, w, label="ViTSAM+LoRA (Oracle Upper-bound)", color=c_ora)
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    # Đánh dấu thêm DS4 All-Tumor E2E (79.80%) bằng điểm diamond
    d_pt = ax.plot(2 + 0.5 * w, ds4_all_dice, marker="D", color="#991b1b", ms=6.2, zorder=5, ls="None", label=f"DS4 E2E All-Tumor ({ds4_all_dice:.1f}%)")
    ax.text(
        1 - 1.5 * w,
        sam_dice[1] * 0.50,
        "Everything",
        ha="center",
        va="center",
        rotation=90,
        fontsize=7.3,
        fontweight="bold",
        color="white",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels, fontweight="bold")
    ax.set_ylim(0, 126)
    ax.set_ylabel("Mask Dice (%) — cao hơn tốt hơn")
    ax.set_title("(a) Độ chồng lấp Mask Dice (%)", fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.3)
    ax.legend(loc="upper left", ncol=2, fontsize=7.3, frameon=True, framealpha=0.95)

    # Panel B: Mask IoU
    ax = axes[1]
    b1 = ax.bar(x - 1.5 * w, sam_iou, w, label="SAM gốc (Oracle)", color=c_sam)
    b2 = ax.bar(x - 0.5 * w, med_iou, w, label="MedSAM (Oracle)", color=c_med)
    b3 = ax.bar(x + 0.5 * w, e2e_iou, w, label="ViTSAM+LoRA (End-to-End)", color=c_e2e)
    b4 = ax.bar(x + 1.5 * w, ora_iou, w, label="ViTSAM+LoRA (Oracle)", color=c_ora)
    for idx_b, bars in enumerate((b1, b2, b3, b4)):
        for i, bar in enumerate(bars):
            h = bar.get_height()
            if idx_b == 0 and i == 1:
                ax.text(bar.get_x() + bar.get_width() / 2, 3.0, "N/A", ha="center", va="bottom", fontsize=7.6, color="#6b7280")
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Mask IoU (%) — cao hơn tốt hơn")
    ax.set_title("(b) Chỉ số Mask IoU (%)", fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.3)

    # Panel C: HD95 (px)
    ax = axes[2]
    w3 = 0.25
    h1 = ax.bar(x - w3, med_hd, w3, label="MedSAM Zero-shot (Oracle)", color=c_med)
    h2 = ax.bar(x, ora_hd, w3, label="ViTSAM+LoRA (Oracle)", color=c_ora)
    h3 = ax.bar(x + w3, e2e_hd, w3, label="ViTSAM+LoRA (End-to-End)", color=c_e2e)
    for bars in (h1, h2, h3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["DS2: indk214\n(crop px)", "DS3: BRISC 2025\n(px @1024)", "DS4: BraTS2020\n(px @1024)"], fontweight="bold")
    ax.set_ylim(0, max(max(med_hd), max(e2e_hd)) * 1.25)
    ax.set_ylabel("HD95 (pixel) — thấp hơn tốt hơn")
    ax.set_title("(c) Sai số đường biên HD95 (px)", fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def plot_fig2_per_class_and_gap(data: Dict[str, Any], out_png: Path) -> None:
    """Biểu đồ 2: Hiệu năng theo nhóm bệnh (Glioma/Meningioma/Pituitary) và Khoảng cách định vị Oracle -> E2E."""
    _set_pub_style()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    t2 = data["table2_per_class"]
    corrs = data["box_mask_correlations"]

    ds2_rows = [r for r in t2 if r["dataset"].startswith("DS2")]
    ds3_rows = [r for r in t2 if r["dataset"].startswith("DS3")]

    fig, axes = plt.subplots(1, 2, figsize=(15.8, 5.8), dpi=220)
    fig.suptitle(
        "Phân tích theo nhóm khối u và tác động của chất lượng hộp định vị tự động",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Per-class comparison on DS2 & DS3
    ax = axes[0]
    labels = [f"DS2\n{r['tumor_class']}" for r in ds2_rows] + [f"DS3\n{r['tumor_class']}" for r in ds3_rows]
    med_v = [r["medsam_oracle_dice_pct"] for r in ds2_rows + ds3_rows]
    ora_v = [r["lora_oracle_dice_pct"] for r in ds2_rows + ds3_rows]
    e2e_v = [r["lora_e2e_dice_pct"] for r in ds2_rows + ds3_rows]

    x = np.arange(len(labels))
    w = 0.25
    b1 = ax.bar(x - w, med_v, w, label="MedSAM Zero-shot (Oracle)", color="#d97706")
    b2 = ax.bar(x, ora_v, w, label="ViTSAM+LoRA (Oracle)", color="#15803d")
    b3 = ax.bar(x + w, e2e_v, w, label="ViTSAM+LoRA (End-to-End)", color="#1d4ed8")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.axvline(2.5, color="#9ca3af", ls="--", lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylim(55, 113)
    ax.set_ylabel("Mask Dice (%)")
    ax.set_title("(a) Mask Dice theo 3 nhóm khối u trên DS2 và DS3", fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.3)
    ax.legend(loc="upper left", ncol=2, fontsize=8.0, frameon=True)

    # Panel B: Localization Gap (Oracle vs E2E) & Box IoU correlation
    ax = axes[1]
    ds_names = [
        "DS2: indk214\n(r TP = {:.2f})".format(corrs["DS2_indk214"]["pearson_r_tp"]),
        "DS3: BRISC 2025\n(r TP = {:.2f})".format(corrs["DS3_BRISC2025"]["pearson_r_tp"]),
        "DS4: BraTS2020\n(r TP = {:.2f})".format(corrs["DS4_BraTS2020"]["pearson_r_tp"]),
    ]
    box_ious = [
        corrs["DS2_indk214"]["mean_box_iou_tp_pct"],
        corrs["DS3_BRISC2025"]["mean_box_iou_tp_pct"],
        corrs["DS4_BraTS2020"]["mean_box_iou_tp_pct"],
    ]
    t1 = data["table1_overall"]
    def _pick_t1(ds: str, grp: str) -> float:
        for r in t1:
            if r["dataset"] == ds and r["method_group"] == grp and r["mask_dice_pct"] is not None:
                return float(r["mask_dice_pct"])
        raise KeyError(f"Missing table1 entry: {ds}/{grp}")

    e2e_dices = [
        _pick_t1("DS2: indk214", "3b. ViTSAM + LoRA (E2E)"),
        _pick_t1("DS3: BRISC 2025", "3b. ViTSAM + LoRA (E2E)"),
        _pick_t1("DS4: BraTS2020", "3b. ViTSAM + LoRA (E2E TP)"),
    ]
    ora_dices = [
        _pick_t1("DS2: indk214", "3a. ViTSAM + LoRA (Oracle)"),
        _pick_t1("DS3: BRISC 2025", "3a. ViTSAM + LoRA (Oracle)"),
        _pick_t1("DS4: BraTS2020", "3a. ViTSAM + LoRA (Oracle)"),
    ]
    gaps = [o - e for o, e in zip(ora_dices, e2e_dices)]

    x2 = np.arange(3)
    w2 = 0.25
    g1 = ax.bar(x2 - w2, box_ious, w2, label="Box IoU tự động (Detected TP)", color="#7c3aed")
    g2 = ax.bar(x2, e2e_dices, w2, label="Mask Dice End-to-End", color="#1d4ed8")
    g3 = ax.bar(x2 + w2, ora_dices, w2, label="Mask Dice Oracle (Cận trên)", color="#15803d")
    for bars in (g1, g2, g3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    for i, gap in enumerate(gaps):
        ax.annotate(
            f"Gap: -{gap:.1f}%",
            xy=(x2[i], e2e_dices[i] + 3.2),
            xytext=(x2[i], ora_dices[i] + 6.8),
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#b91c1c",
            arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0),
        )
    ax.set_xticks(x2)
    ax.set_xticklabels(ds_names, fontweight="bold")
    ax.set_ylim(50, 114)
    ax.set_ylabel("Phần trăm (%)")
    ax.set_title("(b) Tương quan Box IoU ↔ Mask Dice và khoảng cách Oracle → E2E", fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.3)
    ax.legend(loc="upper right", ncol=1, fontsize=8.0, frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def plot_fig3_fp_and_hardware(data: Dict[str, Any], out_png: Path) -> None:
    """Biểu đồ 3: Kiểm soát báo giả (FPR) nhờ Early Exit và hiệu năng phần cứng FP16 vs FP32."""
    _set_pub_style()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    t4 = data["table4_screening_fp"]
    t5 = data["table5_efficiency_hardware"]

    fig, axes = plt.subplots(1, 2, figsize=(15.8, 5.6), dpi=220)
    fig.suptitle(
        "Kiểm soát dương tính giả trên ảnh não lành và hiệu năng triển khai FP16",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: False Positive Rate comparison
    ax = axes[0]
    fp_labels = [
        "SAM Everything\n(Không Prompt)",
        "MedSAM\nNo Gate (DS2/DS3)",
        "ViTSAM+LoRA\nDS1 (OOF)",
        "ViTSAM+LoRA\nDS2 (τ=0.40)",
        "ViTSAM+LoRA\nDS3 (τ=0.35)",
        "ViTSAM+LoRA\nDS4 (τ=0.35)",
    ]
    fp_vals = [
        t4[0]["fpr_pct"],
        100.0,
        t4[3]["fpr_pct"],
        t4[4]["fpr_pct"],
        t4[5]["fpr_pct"],
        t4[6]["fpr_pct"],
    ]
    colors = ["#dc2626", "#991b1b", "#2563eb", "#15803d", "#15803d", "#15803d"]
    y_pos = np.arange(len(fp_labels))
    bars = ax.barh(y_pos, fp_vals, color=colors, height=0.58)
    ax.invert_yaxis()
    for bar, val in zip(bars, fp_vals):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", ha="left", fontsize=8.8, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(fp_labels, fontweight="bold")
    ax.set_xlim(0, 118)
    ax.set_xlabel("Tỷ lệ báo giả / sinh mask ngoài khối u (%) — thấp hơn tốt hơn")
    ax.set_title("(a) Hiệu quả cổng lọc Early Exit chống sinh mask giả", fontweight="bold")
    ax.grid(axis="x", ls="--", alpha=0.3)

    # Panel B: Peak VRAM vs 3D 155-slice scan time across modes
    ax = axes[1]
    hw_rows = t5[2:]  # 3a..3f
    short_labels = [
        "FP32\nBaseline",
        "AMP FP16\n(Tumor)",
        "Pure FP16\n(.half+Merge)",
        "FP16 Mix\n(+Early Exit)",
        "FP16\nEarly Exit",
        "FP16\nCache Hit",
    ]
    vrams = [r["peak_vram_mb"] for r in hw_rows]
    scan_s = [r["scan_155_slices_sec"] for r in hw_rows]
    x = np.arange(len(short_labels))

    b_v = ax.bar(x - 0.18, vrams, width=0.36, color="#6d28d9", alpha=0.90, label="Peak VRAM (MB)")
    ax.set_ylabel("Peak Allocated VRAM (MB)", color="#5b21b6", fontweight="bold")
    ax.set_ylim(0, 3950)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontweight="bold", fontsize=8.6)
    ax.grid(axis="y", ls="--", alpha=0.3)
    for idx_bar, bar in enumerate(b_v):
        h = bar.get_height()
        y_txt = h * 0.28 if idx_bar == 5 else h * 0.48
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_txt,
            f"{int(round(h))}",
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="white",
        )

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    l_t = ax_r.plot(x + 0.18, scan_s, color="#dc2626", marker="o", lw=2.2, ms=6.5, label="Quét 1 ca 3D 155 lát (giây)")
    ax_r.set_ylabel("Thời gian quét 1 ca 3D (giây)", color="#b91c1c", fontweight="bold")
    ax_r.set_ylim(0, 80)
    for xi, ti in zip(x + 0.18, scan_s):
        ax_r.text(xi, ti + 2.6, f"{ti:.1f}s", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#991b1b")

    ax.legend([b_v, l_t[0]], ["Peak VRAM (MB)", "Thời gian quét 155 lát (giây)"], loc="upper right", frameon=True)
    ax.set_title("(b) Tiêu thụ VRAM và thời gian quét 3D trên VGA 8 GB VRAM", fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def run_build(repo_root: Path, out_dir: Path, img_dir: Path) -> Dict[str, Any]:
    """Chạy trọn bộ tổng hợp bảng CSV, JSON và biểu đồ Tuần 6 (Lâm Gia Bảo)."""
    data = build_all_tables(repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(out_dir / "table1_3methods_overall_4datasets.csv", data["table1_overall"])
    _write_csv(out_dir / "table2_3methods_per_class.csv", data["table2_per_class"])
    _write_csv(out_dir / "table3_paired_statistics_and_deltas.csv", data["table3_paired_stats"])
    _write_csv(out_dir / "table4_screening_fp_and_early_exit.csv", data["table4_screening_fp"])
    _write_csv(out_dir / "table5_efficiency_params_hardware_fp16.csv", data["table5_efficiency_hardware"])

    summary_path = out_dir / "week6_3methods_summary.json"
    tmp_json = summary_path.with_suffix(".json.tmp")
    tmp_json.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_json.replace(summary_path)

    plot_fig1_overall_comparison(data, img_dir / "fig1_3methods_overall_dice_iou_hd95.png")
    plot_fig2_per_class_and_gap(data, img_dir / "fig2_per_class_and_localization_gap.png")
    plot_fig3_fp_and_hardware(data, img_dir / "fig3_screening_fp_and_hardware_efficiency.png")
    return data


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Tổng hợp bảng so sánh định lượng 3 phương pháp Tuần 6 (Lâm Gia Bảo).")
    parser.add_argument("--repo-root", type=str, default=".")
    parser.add_argument("--out-dir", type=str, default="reports/tuan6/bao")
    parser.add_argument("--img-dir", type=str, default="image/tuan6/bao")
    args = parser.parse_args(argv)

    repo = Path(args.repo_root).resolve()
    data = run_build(repo, repo / args.out_dir, repo / args.img_dir)
    print(f"Đã xuất 5 bảng CSV + JSON tại: {repo / args.out_dir}")
    print(f"Đã xuất 3 biểu đồ PNG tại: {repo / args.img_dir}")
    print("Tương quan Box IoU <-> Mask Dice:")
    for ds, vals in data["box_mask_correlations"].items():
        print(
            f"  {ds}: n_all={vals['n']} (n_tp={vals['n_tp']}), "
            f"BoxIoU_all={vals['mean_box_iou_pct']}% (TP={vals['mean_box_iou_tp_pct']}%), "
            f"MaskDice={vals['mean_mask_dice_pct']}%, r_all={vals['pearson_r_all']}, r_tp={vals['pearson_r_tp']}"
        )
    print("Kiểm định ghép cặp chính:")
    for row in data["table3_paired_stats"]:
        print(
            f"  {row['dataset']} | {row['comparison']} | {row['metric']}: "
            f"{row['baseline_mean']} -> {row['proposed_mean']} (Δ={row['delta_mean']:+.2f}, win={row['win_rate_pct']}%, p={row['wilcoxon_p']})"
        )


if __name__ == "__main__":
    main()
