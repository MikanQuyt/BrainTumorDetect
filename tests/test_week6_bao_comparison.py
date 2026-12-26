"""Unit tests kiểm chứng tính chính xác và tái lập của bảng đối sánh 3 phương pháp Tuần 6 (Lâm Gia Bảo)."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from eval.build_week6_3methods_bao import (
    build_all_tables,
    build_ds2_matched_test,
    build_ds3_paired_stats,
    load_all_sources,
    run_build,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestWeek6BaoComparison(unittest.TestCase):
    def test_ds2_matched_329_exact_alignment_between_week2_and_week4(self) -> None:
        src = load_all_sources(REPO_ROOT)
        ds2_m = build_ds2_matched_test(src)
        ov = ds2_m["overall"]
        self.assertEqual(ov["n"], 329)

        # Kiểm tra MedSAM Oracle trên 329 test khớp giữa evaluation_summary.json và oracle_results.csv
        self.assertAlmostEqual(ov["sam_oracle"]["dice"] * 100.0, 84.46, places=1)
        self.assertAlmostEqual(ov["medsam_oracle"]["dice"] * 100.0, 84.21, places=1)
        self.assertAlmostEqual(ov["medsam_oracle"]["hd95"], 11.81, places=1)
        self.assertAlmostEqual(ov["lora_oracle"]["dice"] * 100.0, 92.51, places=1)
        self.assertAlmostEqual(ov["lora_oracle"]["iou"] * 100.0, 86.34, places=1)
        self.assertAlmostEqual(ov["lora_oracle"]["hd95"], 6.02, places=1)

        # Kiểm định ghép cặp LoRA > SAM gốc và LoRA > MedSAM có ý nghĩa thống kê rất mạnh
        self.assertGreater(ov["paired_lora_vs_sam_oracle_dice"]["delta_mean"], 8.0)
        self.assertLess(ov["paired_lora_vs_sam_oracle_dice"]["wilcoxon_p"], 1e-40)
        self.assertGreater(ov["paired_lora_vs_medsam_oracle_dice"]["delta_mean"], 8.2)
        self.assertLess(ov["paired_lora_vs_medsam_oracle_hd95"]["delta_mean"], -5.5)

        # Tổng số mẫu theo 3 lớp đúng 329 (83 + 107 + 139)
        cls_sum = sum(ds2_m["per_class"][c]["n"] for c in ("glioma", "meningioma", "pituitary"))
        self.assertEqual(cls_sum, 329)

    def test_ds3_paired_719_and_correlations(self) -> None:
        src = load_all_sources(REPO_ROOT)
        ds3_p = build_ds3_paired_stats(src)
        ov = ds3_p["overall"]
        self.assertEqual(ov["n"], 719)
        self.assertAlmostEqual(ov["zs_dice"], 88.54, places=1)
        self.assertAlmostEqual(ov["lora_dice"], 93.94, places=1)
        self.assertAlmostEqual(ov["zs_hd95"], 21.51, places=1)
        self.assertAlmostEqual(ov["lora_hd95"], 12.50, places=1)
        self.assertGreater(ov["paired_dice"]["win_rate_pct"], 95.0)
        self.assertLess(ov["paired_dice"]["wilcoxon_p"], 1e-80)

        data = build_all_tables(REPO_ROOT)
        corrs = data["box_mask_correlations"]
        self.assertAlmostEqual(corrs["DS2_indk214"]["pearson_r_tp"], 0.94, places=2)
        self.assertAlmostEqual(corrs["DS3_BRISC2025"]["pearson_r_tp"], 0.865, places=2)
        self.assertAlmostEqual(corrs["DS4_BraTS2020"]["pearson_r_tp"], 0.758, places=2)

    def test_tables_match_raw_week4_week5_and_master_baseline(self) -> None:
        data = build_all_tables(REPO_ROOT)
        t1 = data["table1_overall"]
        t4 = data["table4_screening_fp"]
        t5 = data["table5_efficiency_hardware"]

        # Đảm bảo đủ 4 bộ dữ liệu trong Bảng 1
        datasets_in_t1 = {r["dataset"] for r in t1}
        self.assertEqual(
            datasets_in_t1,
            {"DS1: Navoneel", "DS2: indk214", "DS3: BRISC 2025", "DS4: BraTS2020"},
        )

        # Kiểm tra các mốc chính trên DS4 BraTS2020
        ds4_e2e_tp = next(r for r in t1 if r["dataset"] == "DS4: BraTS2020" and r["method_group"] == "3b. ViTSAM + LoRA (E2E TP)")
        ds4_e2e_all = next(r for r in t1 if r["dataset"] == "DS4: BraTS2020" and r["method_group"] == "3b. ViTSAM + LoRA (E2E All)")
        ds4_med = next(r for r in t1 if r["dataset"] == "DS4: BraTS2020" and r["method_group"] == "2. MedSAM")
        self.assertAlmostEqual(ds4_e2e_tp["mask_dice_pct"], 84.16, places=2)
        self.assertAlmostEqual(ds4_e2e_all["mask_dice_pct"], 79.80, places=2)
        self.assertGreater(ds4_e2e_all["mask_dice_pct"], ds4_med["mask_dice_pct"])

        # Kiểm tra Early Exit FPR trên Bảng 4
        fpr_map = {r["dataset"]: r["fpr_pct"] for r in t4}
        self.assertEqual(fpr_map["DS3: BRISC 2025 (no_tumor)"], 100.0)
        self.assertAlmostEqual(fpr_map["DS2: indk214 (1.361 test)"], 1.05, places=2)
        self.assertAlmostEqual(fpr_map["DS3: BRISC 2025 (900 test)"], 1.66, places=2)
        self.assertAlmostEqual(fpr_map["DS4: BraTS2020 (6.175 test)"], 2.93, places=2)

        # Kiểm tra thông số phần cứng trên Bảng 5
        hw_pure = next(r for r in t5 if "Pure FP16" in r["method_config"])
        hw_fp32 = next(r for r in t5 if "FP32 Baseline" in r["method_config"])
        self.assertEqual(hw_fp32["total_params"], 180627703)
        self.assertEqual(hw_fp32["trainable_params"], 5151915)
        self.assertAlmostEqual(hw_fp32["storage_ckpt_mb"], 19.73, places=2)
        self.assertAlmostEqual(hw_pure["peak_vram_mb"], 1595.2, places=1)
        self.assertAlmostEqual(hw_fp32["peak_vram_mb"], 3101.33, places=1)

        # Đối chiếu khớp với master_3methods_baseline_table.csv trên DS3 và DS4
        with (REPO_ROOT / "reports/tuan6/master_3methods_baseline_table.csv").open(encoding="utf-8-sig") as fh:
            master_rows = list(csv.DictReader(fh))
        m_ds3_ora = next(r for r in master_rows if r["dataset"] == "DS3: BRISC 2025" and r["method"].startswith("3a."))
        b_ds3_ora = next(r for r in t1 if r["dataset"] == "DS3: BRISC 2025" and r["method_group"] == "3a. ViTSAM + LoRA (Oracle)")
        self.assertAlmostEqual(float(m_ds3_ora["mask_dice_pct"]), b_ds3_ora["mask_dice_pct"], places=2)
        self.assertAlmostEqual(float(m_ds3_ora["hd95_px"]), b_ds3_ora["hd95_px"], places=2)

        # Xác nhận ghi chú đối chiếu DS2 prompt='oracle_gt' có trong summary
        rec = data["reconciliation"]["ds2_oracle_prompt_key_fix"]["verified_raw_values"]
        self.assertEqual(rec["mask_iou_pct"], 86.34)
        self.assertEqual(rec["hd95_px"], 6.02)

    def test_run_build_writes_valid_outputs_and_repo_artifacts_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_build(REPO_ROOT, tmp_p / "out", tmp_p / "img")
            for name in (
                "table1_3methods_overall_4datasets.csv",
                "table2_3methods_per_class.csv",
                "table3_paired_statistics_and_deltas.csv",
                "table4_screening_fp_and_early_exit.csv",
                "table5_efficiency_params_hardware_fp16.csv",
                "week6_3methods_summary.json",
            ):
                p = tmp_p / "out" / name
                self.assertTrue(p.exists() and p.stat().st_size > 200, f"Missing or empty {name}")
            for png in (
                "fig1_3methods_overall_dice_iou_hd95.png",
                "fig2_per_class_and_localization_gap.png",
                "fig3_screening_fp_and_hardware_efficiency.png",
            ):
                p = tmp_p / "img" / png
                self.assertTrue(p.exists() and p.stat().st_size > 20_000, f"Missing or too small {png}")

        # Kiểm tra các tệp đã sinh thực tế trong reports/tuan6/bao và image/tuan6/bao
        summary_p = REPO_ROOT / "reports/tuan6/bao/week6_3methods_summary.json"
        self.assertTrue(summary_p.exists())
        loaded = json.loads(summary_p.read_text(encoding="utf-8"))
        self.assertEqual(len(loaded["table1_overall"]), 16)
        self.assertEqual(len(loaded["table2_per_class"]), 7)
        self.assertEqual(len(loaded["table3_paired_stats"]), 9)


if __name__ == "__main__":
    unittest.main()
