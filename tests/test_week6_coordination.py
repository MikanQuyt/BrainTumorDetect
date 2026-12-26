"""Unit tests cho bộ điều phối Tuần 6: kiểm toán tính nhất quán, lọc rò rỉ Kịch bản chéo A & trích xuất ca lỗi."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import ViTConfig

from engine.eval_cross_dataset_scenario_a import (
    evaluate_binary_zero_shot_probs,
    evaluate_zero_shot_on_ds1,
    filter_leak_free_records,
    load_vit_lora_checkpoint,
    plot_scenario_a_diagnostics,
    train_combined_ds2_ds3,
)
from eval.audit_week6_consistency import (
    audit_cross_dataset_overlap,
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

    def test_scenario_a_end_to_end_train_reload_and_zero_shot_ds1(self) -> None:
        tiny_cfg = ViTConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            image_size=224,
            patch_size=16,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "dataset" / "imgs"
            img_dir.mkdir(parents=True)

            ds2_recs, ds3_recs, ds1_recs = [], [], []
            for i in range(12):
                img = np.zeros((64, 64, 3), dtype=np.uint8)
                has_tumor = int(i % 2 == 1)
                img[10:54, 10:54] = 80 + i * 5
                if has_tumor:
                    img[20:42, 22:44] = 230
                rel = f"dataset/imgs/sample_{i}.png"
                cv2.imwrite(str(root / rel), img)

                mask_rel = None
                gt_box = None
                if has_tumor:
                    m = np.zeros((64, 64), dtype=np.uint8)
                    m[20:42, 22:44] = 255
                    mask_rel = f"dataset/imgs/mask_{i}.png"
                    cv2.imwrite(str(root / mask_rel), m)
                    gt_box = [22, 20, 44, 42]

                if i < 4:
                    ds2_recs.append({
                        "dataset": "indk214", "split": "train" if i < 2 else "val",
                        "img_path": rel, "mask_path": mask_rel, "has_mask": bool(mask_rel),
                        "has_tumor": has_tumor, "sub_class_label": 1 if has_tumor else 0, "gt_box": gt_box,
                    })
                elif i < 8:
                    ds3_recs.append({
                        "dataset": "brisc2025", "split": "train" if i < 6 else "val",
                        "img_path": rel, "mask_path": mask_rel, "has_mask": bool(mask_rel),
                        "has_tumor": has_tumor, "sub_class_label": 2 if has_tumor else 0, "gt_box": gt_box,
                    })
                else:
                    ds1_recs.append({
                        "dataset": "navoneel", "split": "test",
                        "img_path": rel, "mask_path": None, "has_mask": False,
                        "has_tumor": has_tumor, "sub_class_label": 1 if has_tumor else 0, "gt_box": None,
                    })

            ds1_p = root / "dataset" / "ds1_annotations.json"
            ds2_p = root / "dataset" / "ds2_annotations.json"
            ds3_p = root / "dataset" / "ds3_annotations.json"
            ds1_p.write_text(json.dumps(ds1_recs), encoding="utf-8")
            ds2_p.write_text(json.dumps(ds2_recs), encoding="utf-8")
            ds3_p.write_text(json.dumps(ds3_recs), encoding="utf-8")

            out_dir = root / "out_scenario_a"
            ckpt = train_combined_ds2_ds3(
                ann_files=[str(ds2_p), str(ds3_p)],
                exclude_paths=[ds2_recs[0]["img_path"]],
                out_dir=out_dir,
                device="cpu",
                epochs=1,
                batch_size=2,
                lora_r=4,
                lora_alpha=8,
                use_amp=False,
                seed=7,
                num_workers=0,
                pretrained=False,
                vit_config=tiny_cfg,
                root=root,
            )
            self.assertTrue(ckpt.is_file())

            reloaded = load_vit_lora_checkpoint(
                ckpt,
                device="cpu",
                pretrained=False,
                vit_config=tiny_cfg,
            )
            metrics, pred_rows = evaluate_zero_shot_on_ds1(
                reloaded,
                ann_files=[str(ds1_p)],
                device="cpu",
                batch_size=2,
                use_amp=False,
                thresholds=(0.35, 0.40, 0.50),
                root=root,
            )
            self.assertEqual(metrics["n_samples"], 4)
            self.assertEqual(len(pred_rows), 4)
            self.assertIn("0.35", metrics["thresholds"])

    def test_audit_negative_cases_split_leak_recalc_mismatch_and_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "dataset").mkdir(parents=True)
            # 1. Split leak on volume (BraTS) and img_path (DS2)
            (root / "dataset/brats2020_annotations.json").write_text(json.dumps([
                {"split": "train", "img_path": "a.png", "volume": "BraTS_001"},
                {"split": "val", "img_path": "b.png", "volume": "BraTS_001"},
            ]), encoding="utf-8")
            (root / "dataset/ds2_annotations.json").write_text(json.dumps([
                {"split": "train", "img_path": "shared.png"},
                {"split": "test", "img_path": "shared.png"},
            ]), encoding="utf-8")
            splits = audit_dataset_splits(root)
            self.assertEqual(splits["ds4_brats2020"]["status"], "FAIL")
            self.assertEqual(splits["ds4_brats2020"]["cross_split_group_overlap"], 1)
            self.assertEqual(splits["ds2_indk214"]["status"], "FAIL")
            self.assertEqual(splits["ds2_indk214"]["cross_split_path_overlap"], 1)

            # 2. Recalculation MISMATCH when reported JSON disagrees with raw CSV
            res_dir = root / "reports/tuan5/huy_ds12/results"
            res_dir.mkdir(parents=True)
            with (res_dir / "ds1_predictions.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["true_tumor", "pred_tumor"])
                w.writeheader()
                w.writerow({"true_tumor": 1, "pred_tumor": 1})
                w.writerow({"true_tumor": 1, "pred_tumor": 0})
                w.writerow({"true_tumor": 0, "pred_tumor": 0})
            (res_dir / "ds1_summary.json").write_text(json.dumps({
                "detection_all": {"recall": 0.99, "accuracy": 0.99, "specificity": 1.0}
            }), encoding="utf-8")
            checks, _ = audit_recalculations(root)
            by_name = {c["check"]: c["status"] for c in checks}
            self.assertEqual(by_name["DS1_W5_Tumor_Recall"], "MISMATCH")
            self.assertEqual(by_name["DS1_W5_Accuracy"], "MISMATCH")
            self.assertEqual(by_name["DS1_W5_Specificity"], "PASS")

            # 3. Cross-dataset exact overlap -> WARN_OVERLAP_DETECTED; missing file -> INCOMPLETE
            img_dir = root / "dataset/dedup"
            img_dir.mkdir(parents=True)
            img1 = np.zeros((32, 32, 3), dtype=np.uint8)
            img1[8:24, 8:24] = 200
            img2 = np.zeros((32, 32, 3), dtype=np.uint8)
            img2[4:16, 12:28] = 150
            cv2.imwrite(str(img_dir / "ds1.png"), img1)
            cv2.imwrite(str(img_dir / "ds2_dup.png"), img1)
            cv2.imwrite(str(img_dir / "ds3_ok.png"), img2)
            (root / "dataset/ds1_annotations.json").write_text(json.dumps([{"img_path": "dataset/dedup/ds1.png"}]), encoding="utf-8")
            (root / "dataset/ds2_annotations.json").write_text(json.dumps([{"img_path": "dataset/dedup/ds2_dup.png"}]), encoding="utf-8")
            (root / "dataset/ds3_annotations.json").write_text(json.dumps([{"img_path": "dataset/dedup/ds3_ok.png"}]), encoding="utf-8")
            ov = audit_cross_dataset_overlap(root, scan_images=True)
            self.assertEqual(ov["status"], "WARN_OVERLAP_DETECTED")
            self.assertEqual(ov["exact_pixel_overlap_count"], 1)
            self.assertIn("dataset/dedup/ds2_dup.png", ov["recommended_exclude_from_scenario_a_train"])

            # Missing DS3 image -> INCOMPLETE
            (root / "dataset/ds3_annotations.json").write_text(json.dumps([
                {"img_path": "dataset/dedup/ds3_ok.png"},
                {"img_path": "dataset/dedup/missing.png"},
            ]), encoding="utf-8")
            ov_inc = audit_cross_dataset_overlap(root, scan_images=True)
            self.assertEqual(ov_inc["status"], "INCOMPLETE")
            self.assertEqual(ov_inc["ds3_scanned"], 1)
            self.assertEqual(ov_inc["ds3_expected"], 2)


if __name__ == "__main__":
    unittest.main()
