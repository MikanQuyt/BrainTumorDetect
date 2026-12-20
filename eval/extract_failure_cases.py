"""Trích xuất & phân loại tự động các Ca lỗi (Failure Cases) trên cả 4 bộ dữ liệu MRI.

Phân loại lỗi thành 4 nhóm lâm sàng/kỹ thuật chính (phân vùng theo chế độ loại trừ từng tầng):
  1. `FN_MISSED_TUMOR`: Nhánh 1 ngắt sớm nhầm ảnh có khối u (âm tính giả).
  2. `FP_FALSE_ALARM`: Nhánh 1 báo u nhầm trên ảnh não lành `no_tumor` (dương tính giả).
  3. `TINY_TUMOR_LOW_DICE`: Khối u kích thước siêu nhỏ (`< 1.5%` diện tích ảnh gốc `H×W`) trên nhóm **Detected TP** có `Mask Dice < 0.65`.
  4. `LOCALIZATION_OR_BOUNDARY_ERROR`: Phát hiện đúng (**Detected TP**) nhưng lệch hộp (`Box IoU < 0.50`) hoặc sai số biên lớn (`Mask Dice < 0.65` / `HD95 > 50 px`).

Ghi chú đối chiếu với `eval/analyze_week6_failure_hai.py`:
  - Script này đếm `low_dice_lt65` **chỉ trên nhóm Detected TP** (tách riêng với `FN`), nên `DS1=13`, `DS3=89`, `DS4=297`;
    cộng thêm các ca `FN` phân vùng (`+3`, `+3`, `+189`) sẽ khớp tuyệt đối với tổng All-Tumor `16`, `92`, `486` trong `analyze_week6_failure_hai.py`.
  - Trên DS2, tỷ lệ diện tích u `< 1.5%` ở đây chia trên diện tích ảnh gốc `512×512` (`42` ca), trong khi `analyze_week6_failure_hai.py` chia trên khung não sau cắt sọ `crop_box` (`27` ca).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("true", "1", "yes", "y")


def _f(v: Any) -> float:
    if v is None or v == "" or str(v).lower() in ("nan", "none"):
        return float("nan")
    return float(v)


def extract_failure_cases_across_datasets(repo_root: Path, top_k_per_dataset: int = 12) -> Dict[str, Any]:
    """Quét toàn bộ log per-sample Tuần 5 của DS1–DS4, thống kê & trích xuất danh sách ca lỗi điển hình."""
    all_failures: List[Dict[str, Any]] = []
    dataset_stats: Dict[str, Dict[str, Any]] = {}
    scatter_box_vs_dice: List[Dict[str, Any]] = []

    # 1. DS1 Navoneel (253 ảnh phân loại + 40 ảnh Navoneel-40 phân vùng)
    ds1_p = repo_root / "reports/tuan5/huy_ds12/results/ds1_predictions.csv"
    g40_p = repo_root / "reports/tuan5/huy_ds12/results/ds1_gold40_predictions.csv"
    if ds1_p.exists():
        rows = _read_csv(ds1_p)
        g40_map = {r["sample_id"]: r for r in _read_csv(g40_p)} if g40_p.exists() else {}
        fn_c, fp_c, low_d = 0, 0, 0
        ds1_fails: List[Dict[str, Any]] = []
        for r in rows:
            gt = int(r["true_tumor"])
            pred = int(r["pred_tumor"])
            prob = _f(r["p_tumor"])
            sid = r["sample_id"]
            g40 = g40_map.get(sid)
            dice_v = _f(g40["dice_final"]) if g40 else float("nan")
            gt_px = int(float(g40["gt_pixels"])) if g40 and g40.get("gt_pixels") else -1
            area_pct = (100.0 * gt_px / max(int(r["height"]) * int(r["width"]), 1)) if gt_px > 0 else float("nan")

            if gt == 1 and pred == 0:
                fn_c += 1
                ds1_fails.append({
                    "dataset": "DS1_Navoneel", "sample_id": sid, "true_class": "tumor",
                    "failure_category": "FN_MISSED_TUMOR", "tumor_prob": round(prob, 4),
                    "box_iou": None, "mask_dice": round(dice_v, 4) if not np.isnan(dice_v) else None,
                    "hd95_px": None, "gt_area_pct": round(area_pct, 3) if not np.isnan(area_pct) else None,
                })
            elif gt == 0 and pred == 1:
                fp_c += 1
                ds1_fails.append({
                    "dataset": "DS1_Navoneel", "sample_id": sid, "true_class": "no_tumor",
                    "failure_category": "FP_FALSE_ALARM", "tumor_prob": round(prob, 4),
                    "box_iou": None, "mask_dice": None, "hd95_px": None, "gt_area_pct": 0.0,
                })
            elif g40 and not np.isnan(dice_v) and dice_v < 0.65:
                low_d += 1
                cat = "TINY_TUMOR_LOW_DICE" if (not np.isnan(area_pct) and area_pct < 1.5) else "LOCALIZATION_OR_BOUNDARY_ERROR"
                ds1_fails.append({
                    "dataset": "DS1_Navoneel", "sample_id": sid, "true_class": "tumor",
                    "failure_category": cat, "tumor_prob": round(prob, 4),
                    "box_iou": None, "mask_dice": round(dice_v, 4), "hd95_px": None,
                    "gt_area_pct": round(area_pct, 3) if not np.isnan(area_pct) else None,
                })

        dataset_stats["DS1_Navoneel"] = {
            "n_total": len(rows), "n_seg_eval": len(g40_map),
            "fn_missed_tumor": fn_c, "fp_false_alarm": fp_c, "low_dice_lt65": low_d,
        }
        ds1_fails.sort(key=lambda x: (0 if x["failure_category"] == "FN_MISSED_TUMOR" else 1, x["mask_dice"] if x["mask_dice"] is not None else 1.0))
        all_failures.extend(ds1_fails[:top_k_per_dataset])

    # 2. DS2 indk214 (1.361 ảnh test: 1.032 cls + 329 seg)
    ds2_p = repo_root / "reports/tuan5/huy_ds12/results/ds2_predictions.csv"
    if ds2_p.exists():
        rows = _read_csv(ds2_p)
        fn_c, fp_c, low_d, tiny_c = 0, 0, 0, 0
        ds2_fails: List[Dict[str, Any]] = []
        cls_names = {"0": "no_tumor", "1": "glioma", "2": "meningioma", "3": "pituitary"}
        for r in rows:
            gt = int(r["true_tumor"])
            pred = int(r["pred_tumor"])
            prob = _f(r["p_tumor"])
            cname = cls_names.get(str(r["true_class"]), str(r["true_class"]))
            if gt == 1 and pred == 0:
                fn_c += 1
                ds2_fails.append({
                    "dataset": "DS2_indk214", "sample_id": r["sample_id"], "true_class": cname,
                    "failure_category": "FN_MISSED_TUMOR", "tumor_prob": round(prob, 4),
                    "box_iou": None, "mask_dice": 0.0 if r["source"] == "segmentation" else None,
                    "hd95_px": None, "gt_area_pct": None,
                })
            elif gt == 0 and pred == 1:
                fp_c += 1
                ds2_fails.append({
                    "dataset": "DS2_indk214", "sample_id": r["sample_id"], "true_class": "no_tumor",
                    "failure_category": "FP_FALSE_ALARM", "tumor_prob": round(prob, 4),
                    "box_iou": None, "mask_dice": None, "hd95_px": None, "gt_area_pct": 0.0,
                })
            elif r["source"] == "segmentation":
                dice_v = _f(r["dice_final"])
                biou = _f(r["box_iou"])
                gt_px = int(float(r["gt_pixels"])) if r.get("gt_pixels") else -1
                area_pct = 100.0 * gt_px / max(int(r["height"]) * int(r["width"]), 1) if gt_px > 0 else float("nan")
                if not np.isnan(biou) and not np.isnan(dice_v):
                    scatter_box_vs_dice.append({"dataset": "DS2_indk214", "box_iou": biou, "mask_dice": dice_v})
                if not np.isnan(dice_v) and dice_v < 0.65:
                    low_d += 1
                    is_tiny = (not np.isnan(area_pct)) and area_pct < 1.5
                    if is_tiny:
                        tiny_c += 1
                    ds2_fails.append({
                        "dataset": "DS2_indk214", "sample_id": r["sample_id"], "true_class": cname,
                        "failure_category": "TINY_TUMOR_LOW_DICE" if is_tiny else "LOCALIZATION_OR_BOUNDARY_ERROR",
                        "tumor_prob": round(prob, 4),
                        "box_iou": round(biou, 4) if not np.isnan(biou) else None,
                        "mask_dice": round(dice_v, 4),
                        "hd95_px": None,
                        "gt_area_pct": round(area_pct, 3) if not np.isnan(area_pct) else None,
                    })

        dataset_stats["DS2_indk214"] = {
            "n_total": len(rows), "n_seg_eval": sum(1 for r in rows if r["source"] == "segmentation"),
            "fn_missed_tumor": fn_c, "fp_false_alarm": fp_c, "low_dice_lt65": low_d, "tiny_tumor_low_dice": tiny_c,
        }
        ds2_fails.sort(key=lambda x: (x["mask_dice"] if x["mask_dice"] is not None else 0.5))
        all_failures.extend(ds2_fails[:top_k_per_dataset])

    # 3. DS3 BRISC 2025 (900 test — chế độ box tối ưu)
    ds3_p = repo_root / "reports/tuan5/hai/e2e_brisc2025_per_sample.csv"
    if ds3_p.exists():
        rows = _read_csv(ds3_p)
        # Hybrid chứa đầy đủ 900 dòng (gồm 181 no_tumor); box chứa 719 dòng có u
        hyb_notum = [r for r in rows if r["prompt_mode"] == "hybrid" and int(r["has_tumor_gt"]) == 0]
        box_tum = [r for r in rows if r["prompt_mode"] == "box" and int(r["has_tumor_gt"]) == 1]
        fn_c, fp_c, low_d, high_hd95_c = 0, 0, 0, 0
        ds3_fails: List[Dict[str, Any]] = []

        for r in hyb_notum:
            if not _parse_bool(r["early_exit"]):
                fp_c += 1
                ds3_fails.append({
                    "dataset": "DS3_BRISC2025", "sample_id": r["file"], "true_class": "no_tumor",
                    "failure_category": "FP_FALSE_ALARM", "tumor_prob": round(_f(r["tumor_prob"]), 4),
                    "box_iou": None, "mask_dice": None, "hd95_px": None, "gt_area_pct": 0.0,
                })

        for r in box_tum:
            dice_v = _f(r["post_dice"])
            biou = _f(r["box_iou"])
            hd95 = _f(r["post_hd95"])
            if _parse_bool(r["early_exit"]):
                fn_c += 1
                ds3_fails.append({
                    "dataset": "DS3_BRISC2025", "sample_id": r["file"], "true_class": r["true_class"],
                    "failure_category": "FN_MISSED_TUMOR", "tumor_prob": round(_f(r["tumor_prob"]), 4),
                    "box_iou": 0.0, "mask_dice": 0.0, "hd95_px": None, "gt_area_pct": None,
                })
            else:
                if not np.isnan(biou) and not np.isnan(dice_v):
                    scatter_box_vs_dice.append({"dataset": "DS3_BRISC2025", "box_iou": biou, "mask_dice": dice_v})
                is_low_dice = (not np.isnan(dice_v)) and (dice_v < 0.65)
                is_high_hd95 = (not np.isnan(hd95)) and (hd95 > 50.0)
                if is_low_dice:
                    low_d += 1
                if is_high_hd95:
                    high_hd95_c += 1
                if is_low_dice or is_high_hd95:
                    ds3_fails.append({
                        "dataset": "DS3_BRISC2025", "sample_id": r["file"], "true_class": r["true_class"],
                        "failure_category": "LOCALIZATION_OR_BOUNDARY_ERROR",
                        "tumor_prob": round(_f(r["tumor_prob"]), 4),
                        "box_iou": round(biou, 4) if not np.isnan(biou) else None,
                        "mask_dice": round(dice_v, 4) if not np.isnan(dice_v) else None,
                        "hd95_px": round(hd95, 2) if not np.isnan(hd95) else None,
                        "gt_area_pct": None,
                    })

        dataset_stats["DS3_BRISC2025"] = {
            "n_total": len(hyb_notum) + len(box_tum), "n_seg_eval": len(box_tum),
            "fn_missed_tumor": fn_c, "fp_false_alarm": fp_c,
            "low_dice_lt65": low_d, "high_hd95_gt50": high_hd95_c,
        }
        ds3_fails.sort(key=lambda x: (x["mask_dice"] if x["mask_dice"] is not None else 0.5))
        all_failures.extend(ds3_fails[:top_k_per_dataset])

    # 4. DS4 BraTS2020 (6.175 lát test: 3.373 có u + 2.802 không u)
    ds4_p = repo_root / "reports/tuan5/bao/e2e_brats2020_per_sample.csv"
    if ds4_p.exists():
        rows = _read_csv(ds4_p)
        fn_c, fp_c, low_d, tiny_c = 0, 0, 0, 0
        ds4_fails: List[Dict[str, Any]] = []
        for r in rows:
            gt = int(r["gt_tumor"])
            pred = int(r["pred_tumor"])
            prob = _f(r["tumor_prob"])
            gt_px = int(float(r["gt_mask_px"])) if r.get("gt_mask_px") else 0
            area_pct = 100.0 * gt_px / (240.0 * 240.0) if gt_px > 0 else 0.0
            if gt == 1 and pred == 0:
                fn_c += 1
                if area_pct < 1.5:
                    tiny_c += 1
                ds4_fails.append({
                    "dataset": "DS4_BraTS2020", "sample_id": f"{r['case_id']}_z{int(r['slice']):03d}",
                    "true_class": "whole_tumor", "failure_category": "FN_MISSED_TUMOR",
                    "tumor_prob": round(prob, 4), "box_iou": 0.0, "mask_dice": 0.0,
                    "hd95_px": None, "gt_area_pct": round(area_pct, 3),
                })
            elif gt == 0 and pred == 1:
                fp_c += 1
                ds4_fails.append({
                    "dataset": "DS4_BraTS2020", "sample_id": f"{r['case_id']}_z{int(r['slice']):03d}",
                    "true_class": "no_tumor", "failure_category": "FP_FALSE_ALARM",
                    "tumor_prob": round(prob, 4), "box_iou": None, "mask_dice": None,
                    "hd95_px": None, "gt_area_pct": 0.0,
                })
            elif gt == 1 and pred == 1:
                dice_v = _f(r["post_dice"])
                biou = _f(r["box_iou"])
                hd95 = _f(r["post_hd95_1024"])
                if not np.isnan(biou) and not np.isnan(dice_v):
                    scatter_box_vs_dice.append({"dataset": "DS4_BraTS2020", "box_iou": biou, "mask_dice": dice_v})
                if not np.isnan(dice_v) and dice_v < 0.65:
                    low_d += 1
                    is_tiny = area_pct < 1.5
                    if is_tiny:
                        tiny_c += 1
                    ds4_fails.append({
                        "dataset": "DS4_BraTS2020", "sample_id": f"{r['case_id']}_z{int(r['slice']):03d}",
                        "true_class": "whole_tumor",
                        "failure_category": "TINY_TUMOR_LOW_DICE" if is_tiny else "LOCALIZATION_OR_BOUNDARY_ERROR",
                        "tumor_prob": round(prob, 4),
                        "box_iou": round(biou, 4) if not np.isnan(biou) else None,
                        "mask_dice": round(dice_v, 4),
                        "hd95_px": round(hd95, 2) if not np.isnan(hd95) else None,
                        "gt_area_pct": round(area_pct, 3),
                    })

        dataset_stats["DS4_BraTS2020"] = {
            "n_total": len(rows), "n_seg_eval": sum(1 for r in rows if int(r["gt_tumor"]) == 1),
            "fn_missed_tumor": fn_c, "fp_false_alarm": fp_c, "low_dice_lt65": low_d, "tiny_tumor_involved": tiny_c,
        }
        ds4_fails.sort(key=lambda x: (0 if x["failure_category"] == "TINY_TUMOR_LOW_DICE" else 1, x["mask_dice"] if x["mask_dice"] is not None else 0.5))
        all_failures.extend(ds4_fails[:top_k_per_dataset])

    cat_counts = Counter(r["failure_category"] for r in all_failures)
    return {
        "dataset_failure_stats": dataset_stats,
        "top_index_category_counts": dict(cat_counts),
        "top_failure_cases": all_failures,
        "scatter_box_vs_dice": scatter_box_vs_dice,
    }


def plot_failure_overview(res: Dict[str, Any], out_png: Path) -> None:
    """Xuất biểu đồ 2-panel phân bố lỗi trên 4 bộ dữ liệu & tương quan Box IoU -> Mask Dice."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5})
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.8), dpi=220)
    fig.suptitle(
        "Phân tích Định lượng Ca lỗi (Failure Cases) trên 4 Bộ Dữ liệu MRI — Hệ thống End-to-End ViTSAM + LoRA",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    # Panel (a): Tỷ lệ FN, FP và Phân vùng Dice < 65% trên 4 bộ dữ liệu
    ax0 = axes[0]
    stats = res["dataset_failure_stats"]
    keys = [k for k in ("DS1_Navoneel", "DS2_indk214", "DS3_BRISC2025", "DS4_BraTS2020") if k in stats]
    labels = [k.replace("_", "\n") for k in keys]
    fn_rates = [100.0 * stats[k]["fn_missed_tumor"] / max(stats[k]["n_total"], 1) for k in keys]
    fp_rates = [100.0 * stats[k]["fp_false_alarm"] / max(stats[k]["n_total"], 1) for k in keys]
    lowd_rates = [100.0 * stats[k]["low_dice_lt65"] / max(stats[k]["n_seg_eval"], 1) for k in keys]

    x = np.arange(len(keys))
    w = 0.25
    b1 = ax0.bar(x - w, fn_rates, w, color="#cf222e", label="Bỏ sót u — FN (% toàn tập)")
    b2 = ax0.bar(x, fp_rates, w, color="#d97706", label="Báo giả — FP (% toàn tập)")
    b3 = ax0.bar(x + w, lowd_rates, w, color="#0969da", label="Mask Dice < 65% (% tập phân vùng)")
    for bars in (b1, b2, b3):
        for b in bars:
            ax0.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontweight="bold")
    all_rates = fn_rates + fp_rates + lowd_rates
    y_max = max(max(all_rates) if all_rates else 0.0, 10.0)
    ax0.set_ylim(0, y_max * 1.32)
    ax0.set_ylabel("Tỷ lệ Ca lỗi (%)")
    ax0.grid(axis="y", ls="--", alpha=0.3)
    ax0.legend(loc="upper right", fontsize=8.6, frameon=True)
    ax0.set_title("(a) Tỷ lệ Phân bố Các Nhóm Ca lỗi theo Bộ Dữ liệu", fontweight="bold")

    # Panel (b): Tương quan giữa độ chính xác Hộp tự sinh (Box IoU) và Mask Dice cuối cùng
    ax1 = axes[1]
    pts = res["scatter_box_vs_dice"]
    palette = {"DS2_indk214": "#8250df", "DS3_BRISC2025": "#1a7f37", "DS4_BraTS2020": "#0969da"}
    for ds_key, col in palette.items():
        sub = [p for p in pts if p["dataset"] == ds_key]
        if not sub:
            continue
        bx = np.array([p["box_iou"] * 100.0 for p in sub])
        dy = np.array([p["mask_dice"] * 100.0 for p in sub])
        corr = float(np.corrcoef(bx, dy)[0, 1]) if len(bx) > 2 else float("nan")
        ax1.scatter(bx, dy, s=11, alpha=0.32, color=col, edgecolors="none", label=f"{ds_key.replace('_', ' ')} (n={len(sub)}, r={corr:.2f})")

    ax1.axvline(50.0, color="#cf222e", ls="--", lw=1.1, alpha=0.8)
    ax1.axhline(65.0, color="#d97706", ls=":", lw=1.2, alpha=0.85)
    ax1.set_xlabel("Box IoU tự sinh từ ViTDetBoxHead (%)")
    ax1.set_ylabel("Mask Dice cuối cùng sau MedSAM-LoRA (%)")
    ax1.set_xlim(-2, 102)
    ax1.set_ylim(-2, 112)
    ax1.grid(True, ls="--", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.6, frameon=True, markerscale=2.0)
    ax1.set_title("(b) Tương quan Lỗi Định vị (Box IoU) → Lỗi Phân vùng (Mask Dice)", fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Trích xuất & thống kê tự động Ca lỗi (Failure Cases) trên 4 bộ dữ liệu MRI.")
    p.add_argument("--repo-root", type=str, default=".")
    p.add_argument("--out-dir", type=str, default="reports/tuan6")
    p.add_argument("--fig", type=str, default="image/tuan6/fig2_cross_dataset_failure_overview.png")
    p.add_argument("--top-k", type=int, default=12)
    args = p.parse_args(argv)

    repo = Path(args.repo_root).resolve()
    out_dir = repo / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    res = extract_failure_cases_across_datasets(repo, top_k_per_dataset=args.top_k)
    top_rows = res["top_failure_cases"]
    if top_rows:
        with (out_dir / "failure_cases_top_index.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(top_rows[0].keys()))
            w.writeheader()
            w.writerows(top_rows)

    summary_save = {
        "dataset_failure_stats": res["dataset_failure_stats"],
        "top_index_category_counts": res["top_index_category_counts"],
        "total_top_indexed_cases": len(top_rows),
        "taxonomy_alignment_note": (
            "low_dice_lt65 trong tệp này chỉ tính trên các mẫu Detected TP (tách riêng FN: DS1=13 vs 16 All-Tumor, "
            "DS3=89 vs 92 All-Tumor, DS4=297 vs 486 All-Tumor trong eval/analyze_week6_failure_hai.py); "
            "DS2 tiny_tumor dùng mẫu số diện tích ảnh gốc H×W (42 ca) so với diện tích crop_box của Hải (27 ca); "
            "DS3 dùng ngưỡng HD95 > 50 px (64 ca) so với HD95 > 40 px của Hải (87 ca)."
        ),
        "future_work_note": "Bilateral Symmetry Filtering là hướng phát triển đề xuất nhằm lọc điểm nóng đối xứng giả tại vùng não thất và mạch máu.",
    }
    (out_dir / "failure_cases_summary.json").write_text(
        json.dumps(summary_save, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_failure_overview(res, repo / args.fig)
    print(f"[Failure Cases Extractor] Indexed {len(top_rows)} worst cases across {len(res['dataset_failure_stats'])} datasets.")


if __name__ == "__main__":
    main()
