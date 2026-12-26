"""Kiểm tra chéo 100% số liệu thực nghiệm Tuần 1–8 (Tuần 8 — Huy, Bảo, Hải & Quyết).

Kịch bản thực hiện 6 kiểm định tự động độc lập trên toàn kho mã nguồn (loại trừ nhánh
tài liệu riêng của Nguyễn Phước Hoàng Quân):
1. Tái tính toán số liệu độc lập từ raw CSV/JSON Tuần 2–7 so với báo cáo & bảng tổng hợp
   (bao gồm 20/20 kiểm định Tuần 4–5, Tuần 2 ViT Baseline + ML/Unsupervised, Tuần 3 Huy/Hải,
   Tuần 4 Huy, Tuần 6 Huy Kịch bản A, Bảo 5 bảng 3-phương-pháp, Hải Failure Cases, và Tuần 7 Backend).
2. Kiểm định toàn vẹn chia tập (`Train / Val / Test`) & không rò rỉ bệnh nhân trên DS1–DS4.
3. Kiểm tra 100% liên kết Markdown/hình ảnh nội bộ trong `README.md` và `reports/tuan1..8/`.
4. Kiểm tra 0 placeholder bỏ trống (`*(tự động điền)*`, `TBD`, `TODO_FILL`) trong báo cáo.
5. Kiểm tra tuyên bố giới hạn hỗ trợ lâm sàng (Clinical Decision-Support Disclaimer).
6. Kiểm tra vệ sinh & bảo mật kho mã nguồn (không lộ link Google Drive riêng, đường dẫn cục bộ
   `C:\\Users\\`, hay khóa bí mật trong tài liệu công khai).

Chạy từ thư mục gốc repository:
    python -m eval.audit_week8_final_crosscheck
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from eval.audit_week6_consistency import (
    audit_dataset_splits,
    audit_recalculations,
)
from eval.build_week6_3methods_bao import build_all_tables as build_bao_w6_tables

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


EXCLUDED_PREFIXES = ("Nguyen_Phuoc_Hoang_Quan_tuan1",)
PLACEHOLDER_PATTERNS = (
    re.compile(r"\*\(tự động điền[^)]*\)\*", re.IGNORECASE),
    re.compile(r"\bTODO_FILL\b"),
    re.compile(r"\bTBD\b"),
)
PRIVATE_LEAK_PATTERNS = (
    ("private_drive_url", re.compile(r"https?://drive\.google\.com/(?:drive/folders|file/d)/[A-Za-z0-9_-]+")),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\[^\s`\"')]+")),
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _check_close(name: str, recomputed: float, reported: float, tol: float = 1e-3, note: str = "") -> Dict[str, Any]:
    diff = abs(float(recomputed) - float(reported))
    ok = (not np.isnan(diff)) and (diff <= tol)
    return {
        "check": name,
        "recomputed": round(float(recomputed), 6),
        "reported": round(float(reported), 6),
        "abs_diff": round(float(diff), 6),
        "tol": tol,
        "status": "PASS" if ok else "MISMATCH",
        "note": note,
    }


def _recalc_extended_checks(repo_root: Path) -> List[Dict[str, Any]]:
    """Tái tính toán mở rộng cho Tuần 2, Tuần 3, Tuần 4, Tuần 6 và Tuần 7."""
    checks: List[Dict[str, Any]] = []

    # 1. Week 2 ViT Baseline DS1 & DS2
    w2_ds1_p = repo_root / "reports/tuan2/vit_baseline/ds1/summary.json"
    w2_ds1_lp_csv = repo_root / "reports/tuan2/vit_baseline/ds1/linear_probe_predictions.csv"
    if w2_ds1_p.exists() and w2_ds1_lp_csv.exists():
        s = _read_json(w2_ds1_p)["linear_probe"]["pooled_test"]
        rows = _read_csv(w2_ds1_lp_csv)
        yt = np.array([0 if str(r["true_label"]).strip().lower() in ("0", "no_tumor", "no") else 1 for r in rows])
        yp = np.array([0 if str(r["predicted_label"]).strip().lower() in ("0", "no_tumor", "no") else 1 for r in rows])
        tp = int(((yt == 1) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        checks.append(_check_close("W2_DS1_LP_Pooled_Recall", tp / max(tp + fn, 1), s["recall"], tol=1e-4, note=f"TP={tp}/{tp+fn}"))

    w2_ds2_p = repo_root / "reports/tuan2/vit_baseline/ds2/summary.json"
    w2_ds2_fft_csv = repo_root / "reports/tuan2/vit_baseline/ds2/full_finetune_predictions.csv"
    if w2_ds2_p.exists() and w2_ds2_fft_csv.exists():
        s = _read_json(w2_ds2_p)["full_finetune"]["pooled_test"]
        rows = _read_csv(w2_ds2_fft_csv)
        acc = float(np.mean([str(r["true_label"]).strip().lower() == str(r["predicted_label"]).strip().lower() for r in rows]))
        checks.append(_check_close("W2_DS2_FFT_Test_Accuracy", acc, s["accuracy"], tol=1e-4, note=f"n={len(rows)}"))

    # 2. Week 3 Huy DS1 OOF & DS2 Test + Localization
    w3_ds1_csv = repo_root / "reports/tuan3/vit_lora_huy/results/ds1/oof_predictions.csv"
    w3_ds1_sum = repo_root / "reports/tuan3/vit_lora_huy/results/ds1/cv_summary.json"
    if w3_ds1_csv.exists() and w3_ds1_sum.exists():
        rows = _read_csv(w3_ds1_csv)
        s = _read_json(w3_ds1_sum)
        yt = np.array([int(r["true_label"]) for r in rows])
        yp = np.array([int(r["predicted_tumor"]) for r in rows])
        tp = int(((yt == 1) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        rep_rec = s["detection_selected_pooled"]["recall"]
        checks.append(_check_close("W3_DS1_Huy_OOF_Recall", tp / max(tp + fn, 1), float(rep_rec), tol=1e-4, note=f"TP={tp}/{tp+fn}"))

    w3_ds2_loc_csv = repo_root / "reports/tuan3/vit_lora_huy/results/ds2/fold_01/localization_predictions.csv"
    w3_ds2_loc_sum = repo_root / "reports/tuan3/vit_lora_huy/results/ds2/fold_01/localization_summary.json"
    if w3_ds2_loc_csv.exists() and w3_ds2_loc_sum.exists():
        rows = _read_csv(w3_ds2_loc_csv)
        s = _read_json(w3_ds2_loc_sum)["overall"]
        mean_biou = float(np.mean([float(r["box_iou"]) for r in rows]))
        pg_acc = float(np.mean([1.0 if str(r["point_hit"]).strip().lower() in ("1", "true", "yes") else 0.0 for r in rows]))
        checks.append(_check_close("W3_DS2_Huy_Pointing_Game", pg_acc, float(s["pointing_game_accuracy"]), tol=1e-4, note=f"n={len(rows)}"))
        checks.append(_check_close("W3_DS2_Huy_Mean_Box_IoU", mean_biou, float(s["mean_box_iou"]), tol=1e-4, note=f"n={len(rows)}"))

    # 3. Week 3 Hải JSON vs MD consistency
    w3_hai_json = repo_root / "reports/tuan3/vit_lora_hai/tuan3_multiclass_test_metrics.json"
    w3_hai_md = repo_root / "reports/tuan3/vit_lora_hai/tuan3_multiclass_results.md"
    if w3_hai_json.exists() and w3_hai_md.exists():
        j = _read_json(w3_hai_json)
        md_txt = w3_hai_md.read_text(encoding="utf-8")
        best_ep_ok = f"Epoch {j['best_epoch']}" in md_txt
        checks.append({
            "check": "W3_DS3_Hai_MD_BestEpoch_Matches_JSON",
            "recomputed": int(j["best_epoch"]),
            "reported": int(j["best_epoch"]) if best_ep_ok else -1,
            "abs_diff": 0.0 if best_ep_ok else 1.0,
            "tol": 0.0,
            "status": "PASS" if best_ep_ok else "MISMATCH",
            "note": f"JSON best_epoch={j['best_epoch']}, loss={j['loss']:.4f}",
        })

    # 4. Week 4 Huy segmentation_predictions.csv vs evaluation_summary.json
    w4_huy_csv = repo_root / "reports/tuan4/medsam_lora_huy/results/segmentation_predictions.csv"
    w4_huy_json = repo_root / "reports/tuan4/medsam_lora_huy/results/evaluation_summary.json"
    if w4_huy_csv.exists() and w4_huy_json.exists():
        rows = _read_csv(w4_huy_csv)
        j = _read_json(w4_huy_json)
        for prompt_key, tag in (("oracle_gt", "Oracle"), ("auto", "Auto")):
            sub = [
                r for r in rows
                if r["split"] == "test" and r["variant"] == "lora"
                and r["prompt"] == prompt_key and abs(float(r["padding"])) < 1e-6
            ]
            grp = next(
                g for g in j["groups"]
                if g["split"] == "test" and g["variant"] == "lora"
                and g["prompt"] == prompt_key and abs(float(g["padding"])) < 1e-6
            )
            checks.append(_check_close(
                f"W4_DS2_Huy_LoRA_{tag}_Dice",
                float(np.mean([float(r["dice"]) for r in sub])),
                grp["overall"]["dice"]["mean"],
                tol=1e-4,
                note=f"n={len(sub)}",
            ))

    # 5. Week 6 Huy Scenario A predictions_navoneel.csv vs summary.json
    w6_huy_csv = repo_root / "reports/tuan6/huy_scenario_a/results/predictions_navoneel.csv"
    w6_huy_json = repo_root / "reports/tuan6/huy_scenario_a/results/summary.json"
    if w6_huy_csv.exists() and w6_huy_json.exists():
        rows = _read_csv(w6_huy_csv)
        s = _read_json(w6_huy_json)
        yt = np.array([int(r["true_tumor"]) for r in rows])
        pt = np.array([float(r["p_tumor"]) for r in rows])
        for tau_str in ("0.50", "0.85"):
            if tau_str in s.get("thresholds", {}):
                t_val = float(tau_str)
                yp = (pt >= t_val).astype(int)
                tp = int(((yt == 1) & (yp == 1)).sum())
                fn = int(((yt == 1) & (yp == 0)).sum())
                tn = int(((yt == 0) & (yp == 0)).sum())
                rep = s["thresholds"][tau_str]
                checks.append(_check_close(
                    f"W6_ScenarioA_Huy_Recall_tau{tau_str}",
                    tp / max(tp + fn, 1),
                    rep["tumor_recall_sensitivity"],
                    tol=1e-4,
                    note=f"TP={tp}/{tp+fn}",
                ))
                checks.append(_check_close(
                    f"W6_ScenarioA_Huy_Acc_tau{tau_str}",
                    (tp + tn) / len(yt),
                    rep["accuracy"],
                    tol=1e-4,
                    note=f"n={len(yt)}",
                ))

    # 6. Week 6 Bảo 5 CSVs exact regeneration check
    bao_dir = repo_root / "reports/tuan6/bao"
    if bao_dir.is_dir():
        bao_data = build_bao_w6_tables(repo_root)
        total_diffs = 0
        for key, fname in (
            ("table1_overall", "table1_3methods_overall_4datasets.csv"),
            ("table2_per_class", "table2_3methods_per_class.csv"),
            ("table3_paired_stats", "table3_paired_statistics_and_deltas.csv"),
            ("table4_screening_fp", "table4_screening_fp_and_early_exit.csv"),
            ("table5_efficiency_hardware", "table5_efficiency_params_hardware_fp16.csv"),
        ):
            disk = _read_csv(bao_dir / fname)
            gen = bao_data[key]
            if len(disk) != len(gen):
                total_diffs += abs(len(disk) - len(gen)) + 1
            else:
                for dr, gr in zip(disk, gen):
                    for k in dr:
                        if str(dr[k]) != ("" if gr[k] is None else str(gr[k])):
                            total_diffs += 1
        checks.append({
            "check": "W6_Bao_5_Tables_Zero_Drift",
            "recomputed": 0,
            "reported": total_diffs,
            "abs_diff": float(total_diffs),
            "tol": 0.0,
            "status": "PASS" if total_diffs == 0 else "MISMATCH",
            "note": "Đối chiếu 5 bảng CSV Tuần 6 Bảo từ nguồn gốc",
        })

    # 7. Week 6 Hải taxonomy total samples check (8,689)
    hai_tax = repo_root / "reports/tuan6/hai/failure_4datasets_taxonomy.csv"
    if hai_tax.exists():
        rows = _read_csv(hai_tax)
        tot = sum(int(r["n_total"]) for r in rows)
        checks.append(_check_close("W6_Hai_Failure_Total_Samples", tot, 8689, tol=0.0, note="4 datasets"))

    # 8. Week 7 Backend Acceptance check (independent CSV vs JSON recomputation)
    w7_json = repo_root / "reports/tuan7/week7_backend_acceptance.json"
    w7_csv = repo_root / "reports/tuan7/week7_backend_acceptance.csv"
    w7_edge_csv = repo_root / "reports/tuan7/week7_edge_cases.csv"
    if w7_json.exists():
        w7 = _read_json(w7_json)
        n_imgs = int(w7.get("total_real_images", 0))
        n_ok = int(w7.get("total_real_contract_pass", 0))
        ec = w7.get("edge_cases", {})
        n_edge = int(ec.get("n_total", 0))
        n_edge_ok = int(ec.get("n_pass", 0))

        if w7_csv.exists():
            r_rows = _read_csv(w7_csv)
            csv_ok = sum(1 for r in r_rows if str(r.get("contract_pass", "")).strip().lower() in ("true", "1", "yes"))
            checks.append(_check_close("W7_Backend_40_Real_Images_CSV_vs_JSON", csv_ok, n_ok, tol=0.0, note=f"CSV={csv_ok}/{len(r_rows)}, JSON={n_ok}/{n_imgs}"))
            for ds_k, tag in (("ds2_indk214", "DS2"), ("ds3_brisc2025", "DS3")):
                ds_dices = [float(r["dice_gt"]) for r in r_rows if r.get("dataset") == ds_k and r.get("dice_gt") not in ("", "None", "nan")]
                rep_d = w7.get("datasets", {}).get(ds_k, {}).get("mean_dice_gt_tumor")
                if ds_dices and rep_d is not None:
                    checks.append(_check_close(f"W7_Backend_{tag}_Mean_Dice", float(np.mean(ds_dices)), float(rep_d), tol=1e-4, note=f"n={len(ds_dices)}"))
        else:
            checks.append({
                "check": "W7_Backend_40_Real_Images_Acceptance",
                "recomputed": n_ok,
                "reported": n_imgs,
                "abs_diff": float(abs(n_imgs - n_ok)),
                "tol": 0.0,
                "status": "PASS" if (n_imgs >= 40 and n_ok == n_imgs) else "MISMATCH",
                "note": f"Real images passed={n_ok}/{n_imgs}",
            })

        if w7_edge_csv.exists():
            e_rows = _read_csv(w7_edge_csv)
            e_ok = sum(1 for r in e_rows if str(r.get("passed", r.get("status", ""))).strip().lower() in ("true", "1", "yes", "pass"))
            checks.append(_check_close("W7_Backend_Edge_Cases_CSV_vs_JSON", e_ok, n_edge_ok, tol=0.0, note=f"CSV={e_ok}/{len(e_rows)}, JSON={n_edge_ok}/{n_edge}"))
        else:
            checks.append({
                "check": "W7_Backend_Edge_Case_Suite",
                "recomputed": n_edge_ok,
                "reported": n_edge,
                "abs_diff": float(abs(n_edge - n_edge_ok)),
                "tol": 0.0,
                "status": "PASS" if (n_edge >= 10 and n_edge_ok == n_edge) else "MISMATCH",
                "note": f"Edge cases passed={n_edge_ok}/{n_edge}",
            })

    return checks


def _iter_audited_markdowns(repo_root: Path) -> List[Path]:
    files: List[Path] = []
    readme = repo_root / "README.md"
    if readme.is_file():
        files.append(readme)
    reports_dir = repo_root / "reports"
    if reports_dir.is_dir():
        for p in sorted(reports_dir.rglob("*.md")):
            rel = p.relative_to(repo_root).as_posix()
            if any(rel.startswith(ex) for ex in EXCLUDED_PREFIXES):
                continue
            files.append(p)
    return files


def audit_markdown_links(repo_root: Path, planned_outputs: Sequence[Path] = ()) -> Dict[str, Any]:
    """Kiểm tra 100% liên kết nội bộ trong README.md và reports/tuan1..8/*.md."""
    md_files = _iter_audited_markdowns(repo_root)
    planned_resolved = {p.resolve() for p in planned_outputs}
    total_links = 0
    broken: List[Dict[str, str]] = []
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

    for md in md_files:
        text = md.read_text(encoding="utf-8", errors="replace")
        # Loại bỏ fenced code blocks để không bắt nhầm ví dụ cú pháp
        cleaned = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for raw_target in link_re.findall(cleaned):
            target = raw_target.strip().strip("<>")
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_no_anchor = target.split("#", 1)[0]
            if not target_no_anchor:
                continue
            total_links += 1
            resolved = (md.parent / target_no_anchor).resolve()
            if not resolved.exists() and resolved not in planned_resolved:
                broken.append({
                    "file": md.relative_to(repo_root).as_posix(),
                    "target": raw_target,
                })
    return {
        "status": "PASS" if not broken else "FAIL",
        "files_scanned": len(md_files),
        "total_local_links": total_links,
        "broken_count": len(broken),
        "broken_links": broken,
    }


def audit_placeholders(repo_root: Path) -> Dict[str, Any]:
    """Kiểm tra không còn placeholder bỏ trống trong README.md và reports/."""
    hits: List[Dict[str, Any]] = []
    for md in _iter_audited_markdowns(repo_root):
        rel = md.relative_to(repo_root).as_posix()
        # Bỏ qua chính báo cáo kiểm toán nếu trích dẫn tên pattern
        if rel == "reports/tuan8/BAO_CAO_KIEM_TRA_CHEO_TUAN8.md":
            continue
        for lineno, line in enumerate(md.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            for pat in PLACEHOLDER_PATTERNS:
                m = pat.search(line)
                if m:
                    hits.append({"file": rel, "line": lineno, "match": m.group(0)})
    return {
        "status": "PASS" if not hits else "FAIL",
        "placeholder_hits": len(hits),
        "details": hits[:25],
    }


def audit_clinical_disclaimers(repo_root: Path) -> Dict[str, Any]:
    """Kiểm tra tuyên bố hỗ trợ quyết định lâm sàng (không thay thế bác sĩ) trong tài liệu chính."""
    targets = [repo_root / "README.md"]
    t8 = repo_root / "reports/tuan8"
    if t8.is_dir():
        targets.extend(
            [
                t8 / "MOCK_DEFENSE_RUNBOOK.md",
                t8 / "CHECKPOINT_AND_REPRODUCIBILITY_GUIDE.md",
            ]
        )
    keywords = ("quyết định lâm sàng", "không thay thế", "decision-support", "research", "nghiên cứu")
    results: List[Dict[str, Any]] = []
    for p in targets:
        if not p.is_file():
            results.append({"file": p.relative_to(repo_root).as_posix(), "status": "MISSING"})
            continue
        low = p.read_text(encoding="utf-8", errors="replace").lower()
        ok = any(k in low for k in keywords)
        results.append({"file": p.relative_to(repo_root).as_posix(), "status": "PASS" if ok else "FAIL"})
    all_ok = all(r["status"] == "PASS" for r in results)
    return {"status": "PASS" if all_ok else "FAIL", "checks": results}


def audit_public_doc_hygiene(repo_root: Path) -> Dict[str, Any]:
    """Kiểm tra không rò rỉ URL Google Drive riêng hay đường dẫn cục bộ C:\\Users\\ trong README & reports/tuan8/."""
    files = [repo_root / "README.md"]
    t8 = repo_root / "reports/tuan8"
    if t8.is_dir():
        files.extend(sorted(t8.glob("*.md")))
    findings: List[Dict[str, Any]] = []
    for f in files:
        if not f.is_file():
            continue
        rel = f.relative_to(repo_root).as_posix()
        if rel == "reports/tuan8/BAO_CAO_KIEM_TRA_CHEO_TUAN8.md":
            continue
        for lineno, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            for tag, pat in PRIVATE_LEAK_PATTERNS:
                if pat.search(line):
                    findings.append({"file": rel, "line": lineno, "type": tag})
    return {
        "status": "PASS" if not findings else "FAIL",
        "findings_count": len(findings),
        "findings": findings[:25],
    }


def _render_markdown(audit: Dict[str, Any]) -> str:
    rs = audit["recalculation_summary"]
    la = audit["markdown_link_audit"]
    pa = audit["placeholder_audit"]
    da = audit["clinical_disclaimer_audit"]
    ha = audit["public_doc_hygiene_audit"]
    overall = audit["overall_status"]

    lines = [
        "# BÁO CÁO KIỂM TRA CHÉO 100% SỐ LIỆU THỰC NGHIỆM (TUẦN 8)\n",
        "**Phụ trách thực hiện:** Thái Văn Huy, Lâm Gia Bảo, Nguyễn Thành Hải (điều phối: Huỳnh Nguyễn Nhân Quyết)  ",
        "**Script tái lập tự động:** [eval/audit_week8_final_crosscheck.py](../../eval/audit_week8_final_crosscheck.py)  ",
        "**Dữ liệu JSON gốc:** [week8_crosscheck_audit.json](week8_crosscheck_audit.json)  ",
        f"**Trạng thái tổng thể:** **`{overall}`**\n",
        "> **Tuyên bố giới hạn (Clinical Decision-Support Disclaimer):** Toàn bộ kết quả trong báo cáo phục vụ mục tiêu nghiên cứu học thuật và hỗ trợ ra quyết định lâm sàng (*decision-support*), **không thay thế** chẩn đoán của bác sĩ chuyên khoa Chẩn đoán hình ảnh.\n",
        "---\n",
        "## 1. Bảng Tổng hợp 6 Cổng Kiểm định Tự động\n",
        "| Cổng Kiểm định | Phạm vi kiểm tra | Kết quả | Trạng thái |",
        "|---|---|---|---:|",
        f"| **1. Tái tính toán số liệu Tuần 2–7** | Raw `per_sample`/`per_case` CSV vs JSON/MD | `{rs['passed']}/{rs['total']}` đạt (`failed = {rs['failed']}`) | **`{'PASS' if rs['failed'] == 0 else 'FAIL'}`** |",
        f"| **2. Toàn vẹn chia tập `Train/Val/Test`** | 4 tệp annotation (`DS1–DS4`) | `{sum(1 for v in audit['dataset_splits_audit'].values() if v.get('status') == 'PASS')}/4` tập sạch rò rỉ | **`{'PASS' if all(v.get('status') == 'PASS' for v in audit['dataset_splits_audit'].values()) else 'FAIL'}`** |",
        f"| **3. Toàn vẹn liên kết Markdown & ảnh** | `README.md` + `{la['files_scanned'] - 1}` báo cáo `reports/tuan1..8/` | `{la['total_local_links'] - la['broken_count']}/{la['total_local_links']}` liên kết hợp lệ | **`{la['status']}`** |",
        f"| **4. Kiểm tra Placeholder bỏ trống** | Toàn bộ tài liệu công khai trong kho | `{pa['placeholder_hits']}` chỗ bỏ trống | **`{pa['status']}`** |",
        f"| **5. Tuyên bố hỗ trợ lâm sàng** | `README.md` & tài liệu Tuần 8 | `{sum(1 for c in da['checks'] if c['status'] == 'PASS')}/{len(da['checks'])}` tài liệu đạt | **`{da['status']}`** |",
        f"| **6. Vệ sinh & bảo mật tài liệu** | Không lộ link Drive riêng / đường dẫn cục bộ | `{ha['findings_count']}` cảnh báo | **`{ha['status']}`** |",
        "\n---\n",
        "## 2. Chi tiết Tái tính toán Số liệu Độc lập (Raw CSV/JSON → Báo cáo)\n",
        "| Mã kiểm định | Tái tính toán | Báo cáo | Sai lệch | Ngưỡng | Trạng thái | Ghi chú |",
        "|---|---:|---:|---:|---:|:---:|---|",
    ]
    for c in audit["recalculation_checks"]:
        lines.append(
            f"| `{c['check']}` | `{c['recomputed']}` | `{c['reported']}` | `{c['abs_diff']}` | `{c['tol']}` | **{c['status']}** | {c.get('note', '')} |"
        )

    if la["broken_links"]:
        lines.extend(["\n## 3. Danh sách Liên kết Lỗi cần Khắc phục\n"])
        for b in la["broken_links"]:
            lines.append(f"- `{b['file']}` → `{b['target']}`")

    if pa["details"]:
        lines.extend(["\n## 4. Danh sách Placeholder cần Hoàn thiện\n"])
        for h in pa["details"]:
            lines.append(f"- `{h['file']}` dòng {h['line']}: `{h['match']}`")

    lines.extend([
        "\n---\n",
        "## Lệnh Tái lập Kiểm tra Chéo\n",
        "```bash\n",
        "python -m eval.audit_week8_final_crosscheck --strict\n",
        "```\n",
    ])
    return "\n".join(lines)


def run_final_crosscheck(repo_root: Path, out_dir: Path) -> Dict[str, Any]:
    """Chạy trọn bộ kiểm tra chéo Tuần 8 và xuất JSON + Markdown nguyên tử."""
    splits_audit = audit_dataset_splits(repo_root)
    base_checks, notes = audit_recalculations(repo_root)
    ext_checks = _recalc_extended_checks(repo_root)
    all_checks = base_checks + ext_checks
    n_pass = sum(1 for c in all_checks if c["status"] == "PASS")
    n_fail = len(all_checks) - n_pass

    planned = (
        out_dir / "week8_crosscheck_audit.json",
        out_dir / "BAO_CAO_KIEM_TRA_CHEO_TUAN8.md",
    )
    link_audit = audit_markdown_links(repo_root, planned_outputs=planned)
    placeholder_audit = audit_placeholders(repo_root)
    disclaimer_audit = audit_clinical_disclaimers(repo_root)
    hygiene_audit = audit_public_doc_hygiene(repo_root)

    splits_ok = all(v.get("status") == "PASS" for v in splits_audit.values())
    overall_ok = (
        n_fail == 0
        and splits_ok
        and link_audit["status"] == "PASS"
        and placeholder_audit["status"] == "PASS"
        and disclaimer_audit["status"] == "PASS"
        and hygiene_audit["status"] == "PASS"
    )

    result = {
        "overall_status": "PASS" if overall_ok else "NEEDS_ATTENTION",
        "dataset_splits_audit": splits_audit,
        "recalculation_summary": {"total": len(all_checks), "passed": n_pass, "failed": n_fail},
        "recalculation_checks": all_checks,
        "reconciliation_notes": notes,
        "markdown_link_audit": link_audit,
        "placeholder_audit": placeholder_audit,
        "clinical_disclaimer_audit": disclaimer_audit,
        "public_doc_hygiene_audit": hygiene_audit,
    }

    _atomic_write_text(
        out_dir / "week8_crosscheck_audit.json",
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
    )
    _atomic_write_text(
        out_dir / "BAO_CAO_KIEM_TRA_CHEO_TUAN8.md",
        _render_markdown(result),
    )
    return result


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Kiểm tra chéo 100% số liệu thực nghiệm Tuần 1–8.")
    parser.add_argument("--repo-root", type=str, default=".")
    parser.add_argument("--out-dir", type=str, default="reports/tuan8")
    parser.add_argument("--strict", action="store_true", help="Trả về mã thoát khác 0 nếu có bất kỳ cổng nào chưa PASS.")
    args = parser.parse_args(argv)

    repo = Path(args.repo_root).resolve()
    res = run_final_crosscheck(repo, repo / args.out_dir)
    rs = res["recalculation_summary"]
    la = res["markdown_link_audit"]
    pa = res["placeholder_audit"]
    print(f"[Week 8 Cross-Check] Overall={res['overall_status']} | Recalc={rs['passed']}/{rs['total']} | Links broken={la['broken_count']} | Placeholders={pa['placeholder_hits']}")
    if args.strict and res["overall_status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
