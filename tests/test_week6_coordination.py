"""Unit tests cho bộ điều phối Tuần 6: kiểm toán tính nhất quán, lọc rò rỉ Kịch bản chéo A & trích xuất ca lỗi."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from engine.eval_cross_dataset_scenario_a import (
    evaluate_binary_zero_shot_probs,
    filter_leak_free_records,
    plot_scenario_a_diagnostics,
)
from eval.audit_week6_consistency import (
    audit_dataset_splits,
    audit_recalculations,
    compute_pixel_sha256_and_dhash,
)
from eval.extract_failure_cases import (
    extract_failure_cases_across_datasets,
    plot_failure_overview,
)


class TestWeek6Coordination(unittest.TestCase):
    def test_pixel_sha256_and_dhash_detects_identical_and_different_images(self) -> None:
        img_a = np.zeros((64, 64, 3), dtype=np.uint8)
        img_a[16:48, 20:50] = 200
        img_b = img_a.copy()
        img_c = np.zeros((64, 64, 3), dtype=np.uint8)
        img_c[10:30, 10:30] = 180

        sha_a, dh_a = compute_pixel_sha256_and_dhash(img_a)
        sha_b, dh_b = compute_pixel_sha256_and_dhash(img_b)
        sha_c, dh_c = compute_pixel_sha256_and_dhash(img_c)

        self.assertEqual(sha_a, sha_b)
        self.assertEqual(dh_a, dh_b)
        self.assertNotEqual(sha_a, sha_c)
        self.assertNotEqual(dh_a, dh_c)

    def test_filter_leak_free_records_removes_overlap(self) -> None:
        recs = [
            {"img_path": "dataset/ds2_cropped/images/a.png"},
            {"img_path": "dataset/ds2_cropped/images/dup.png"},
            {"img_path": "dataset/ds3_processed/images/b.png"},
        ]
        kept, n_removed = filter_leak_free_records(recs, ["dataset/ds2_cropped/images/dup.png"])
        self.assertEqual(n_removed, 1)
        self.assertEqual(len(kept), 2)
        self.assertNotIn("dataset/ds2_cropped/images/dup.png", [r["img_path"] for r in kept])

    def test_scenario_a_metrics_and_diagnostic_plot(self) -> None:
        y_true = np.array([0] * 20 + [1] * 30, dtype=int)
        probs = np.concatenate([np.linspace(0.02, 0.42, 20), np.linspace(0.32, 0.99, 30)])
        res = evaluate_binary_zero_shot_probs(y_true, probs, thresholds=(0.35, 0.40, 0.50))

        self.assertEqual(res["n_samples"], 50)
        self.assertGreater(res["binary_roc_auc"], 0.95)
        self.assertGreater(res["pr_auc_ap"], 0.95)
        self.assertGreater(res["thresholds"]["0.35"]["tumor_recall_sensitivity"], 0.90)

        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "scenario_a.png"
            plot_scenario_a_diagnostics(res, primary_tau=0.35, out_png=out_png)
            self.assertTrue(out_png.exists() and out_png.stat().st_size > 10_000)

    def test_real_repo_consistency_recalculations_and_failure_extraction(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        splits = audit_dataset_splits(repo)
        for ds_k in ("ds1_navoneel", "ds2_indk214", "ds3_brisc2025", "ds4_brats2020"):
            self.assertEqual(splits[ds_k]["status"], "PASS", f"Split overlap found on {ds_k}")

        checks, _ = audit_recalculations(repo)
        self.assertGreaterEqual(len(checks), 15)
        for chk in checks:
            self.assertEqual(chk["status"], "PASS", f"Recalculation mismatch: {chk}")

        fail_res = extract_failure_cases_across_datasets(repo, top_k_per_dataset=5)
        self.assertEqual(len(fail_res["dataset_failure_stats"]), 4)
        self.assertGreater(len(fail_res["top_failure_cases"]), 10)
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "failures.png"
            plot_failure_overview(fail_res, out_png)
            self.assertTrue(out_png.exists() and out_png.stat().st_size > 10_000)


if __name__ == "__main__":
    unittest.main()
