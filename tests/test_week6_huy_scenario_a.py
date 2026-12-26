"""Offline integration & regression tests for Huy's Week 6 Scenario A pipeline (DS2+DS3 -> DS1 Navoneel)."""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from transformers import ViTConfig

from data.prepare_scenario_a_huy import _popcount_u64, compare_images, fingerprint, prepare_image
from engine.train_scenario_a_huy import evaluate, source_validation, train
from experiments.vit_data import Sample

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_vit_cfg() -> ViTConfig:
    return ViTConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        image_size=224,
        patch_size=16,
    )


def _synthetic_mri(seed: int, has_tumor: bool, flip_h: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((96, 96, 3), dtype=np.uint8)
    cv2.ellipse(img, (48, 48), (34, 40), 0, 0, 360, (90, 90, 90), -1)
    noise = rng.integers(-8, 9, size=(96, 96, 1), dtype=np.int16)
    brain_mask = img[..., :1] > 0
    img = np.where(brain_mask, np.clip(img.astype(np.int16) + noise, 20, 180), 0).astype(np.uint8)
    if has_tumor:
        cv2.circle(img, (58, 42), 11, (225, 225, 225), -1)
    if flip_h:
        img = img[:, ::-1, :].copy()
    return img


class TestHuyWeek6ScenarioA(unittest.TestCase):
    def test_popcount_u64_matches_python_bit_count(self) -> None:
        rng = np.random.default_rng(123)
        vals = rng.integers(0, np.iinfo(np.uint64).max, size=(5, 7), dtype=np.uint64)
        got = _popcount_u64(vals)
        expected = np.vectorize(lambda x: int(x).bit_count())(vals)
        np.testing.assert_array_equal(got, expected)

    def test_fingerprint_and_compare_images_detect_exact_and_mirrored_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_a = _synthetic_mri(1, has_tumor=True, flip_h=False)
            img_a_flip = _synthetic_mri(1, has_tumor=True, flip_h=True)
            img_b = _synthetic_mri(99, has_tumor=False, flip_h=False)
            # Make img_b clearly structurally distinct
            cv2.rectangle(img_b, (25, 25), (45, 70), (200, 200, 200), -1)

            paths = []
            for name, arr in (("a_src.png", img_a), ("a_flip.png", img_a_flip), ("b_diff.png", img_b), ("a_tgt.png", img_a)):
                p = root / name
                cv2.imwrite(str(p), arr)
                paths.append(p)

            digests = []
            hashes = np.empty((4, 3), dtype=np.uint64)
            vectors = np.empty((4, 3, 48 * 48), dtype=np.float32)
            for idx, p in enumerate(paths):
                proc, dig, views = prepare_image(p, 224, audit=True)
                self.assertEqual(proc.shape, (224, 224))
                self.assertEqual(proc.dtype, np.uint8)
                digests.append(dig)
                hashes[idx] = [v[0] for v in views]
                vectors[idx] = [v[1] for v in views]

            matches = compare_images([0, 1, 2], np.array([3]), hashes, vectors, digests)
            self.assertIn(0, matches)
            self.assertEqual(matches[0][1], "exact_pixels")
            self.assertIn(1, matches)
            self.assertEqual(matches[1][1], "mirrored_crop_phash_correlation")
            self.assertNotIn(2, matches)

            # Empty left/right inputs must not crash
            self.assertEqual(compare_images([], np.array([3]), hashes, vectors, digests), {})
            self.assertEqual(compare_images([0], np.array([], dtype=int), hashes, vectors, digests), {})

    def test_train_resume_non_improving_epoch_and_evaluate_end_to_end(self) -> None:
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            tiny_cfg = _make_tiny_vit_cfg()
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                prep = root / "prepared"
                prep.mkdir()

                # Build minimal prepared source dataset: 2 sources * 2 splits * 4 classes = 16 images
                rows = []
                imgs = []
                idx = 0
                for ds in ("indk214", "brisc2025"):
                    for split in ("train", "val"):
                        for label in range(4):
                            mri = _synthetic_mri(10 + idx, has_tumor=(label > 0))
                            gray = cv2.resize(cv2.cvtColor(mri, cv2.COLOR_BGR2GRAY), (224, 224))
                            imgs.append(gray)
                            rows.append({
                                "sample_id": f"{ds}_{split}_{label}.png",
                                "dataset": ds,
                                "split": split,
                                "source": "classification",
                                "label": label,
                                "keep": True,
                            })
                            idx += 1

                np.save(prep / "source_images.npy", np.stack(imgs, axis=0).astype(np.uint8))
                (prep / "source_manifest.json").write_text(json.dumps(rows), encoding="utf-8")
                (prep / "source_audit.json").write_text(json.dumps({"image_size": 224}), encoding="utf-8")

                out_train = root / "train_out"
                orig_sv = source_validation
                call_n = {"k": 0}

                orig_train_args_1 = argparse.Namespace(
                    prepared=prep, out=out_train, epochs=1, batch_size=4, seed=42,
                    resume=False, device="cpu", backbone=None,
                )
                train(orig_train_args_1, vit_config=tiny_cfg)

                # Guard: re-running without --resume must fail
                with self.assertRaises(FileExistsError):
                    train(orig_train_args_1, vit_config=tiny_cfg)

                # Guard: resuming with mismatched config must fail
                with self.assertRaises(ValueError):
                    bad_resume = argparse.Namespace(
                        prepared=prep, out=out_train, epochs=2, batch_size=4, seed=42,
                        resume=True, device="cpu", backbone=None,
                    )
                    train(bad_resume, vit_config=tiny_cfg)

                # Real mid-run resume test: create 2-epoch run that saves epoch 1, then resume to epoch 2 with lower val_auc
                out_res = root / "resume_out"
                train_args_res = argparse.Namespace(
                    prepared=prep, out=out_res, epochs=2, batch_size=4, seed=42,
                    resume=False, device="cpu", backbone=None,
                )
                call_n["k"] = 0

                def _sv_stop_after_1(v_rows, v_y, probs):
                    call_n["k"] += 1
                    if call_n["k"] == 2:
                        raise KeyboardInterrupt("simulated disconnect during epoch 2")
                    per_src, _, curve, sel = orig_sv(v_rows, v_y, probs)
                    return per_src, 0.99, curve, sel

                with patch("engine.train_scenario_a_huy.source_validation", side_effect=_sv_stop_after_1):
                    with self.assertRaises(KeyboardInterrupt):
                        train(train_args_res, vit_config=tiny_cfg)

                # Resume epoch 2 with LOWER val_auc (0.50 <= 0.99) -> must NOT raise UnboundLocalError!
                def _sv_lower(v_rows, v_y, probs):
                    per_src, _, curve, sel = orig_sv(v_rows, v_y, probs)
                    return per_src, 0.50, curve, sel

                resume_args = argparse.Namespace(
                    prepared=prep, out=out_res, epochs=2, batch_size=4, seed=42,
                    resume=True, device="cpu", backbone=None,
                )
                with patch("engine.train_scenario_a_huy.source_validation", side_effect=_sv_lower):
                    train(resume_args, vit_config=tiny_cfg)

                self.assertTrue((out_res / "best_adapter.pt").is_file())
                sel_json = json.loads((out_res / "selection.json").read_text(encoding="utf-8"))
                self.assertEqual(sel_json["epoch"], 1)  # best remained epoch 1

                # Build synthetic Navoneel folder (4 yes, 4 no) and run evaluate()
                nav_root = root / "navoneel"
                (nav_root / "yes").mkdir(parents=True)
                (nav_root / "no").mkdir(parents=True)
                synth_samples = []
                for i in range(4):
                    py = nav_root / "yes" / f"Y{i}.png"
                    pn = nav_root / "no" / f"N{i}.png"
                    cv2.imwrite(str(py), _synthetic_mri(500 + i, has_tumor=True))
                    cv2.imwrite(str(pn), _synthetic_mri(600 + i, has_tumor=False))
                    synth_samples.append(Sample(py, 1, ""))
                    synth_samples.append(Sample(pn, 0, ""))

                out_eval = root / "eval_out"
                eval_args = argparse.Namespace(
                    checkpoint=out_res / "best_adapter.pt",
                    navoneel=nav_root,
                    out=out_eval,
                    batch_size=4,
                    device="cpu",
                    backbone=None,
                )
                with patch("engine.train_scenario_a_huy.collect_samples", return_value=(synth_samples, ("no_tumor", "tumor"))):
                    # Mismatched frozen backbone seed must be rejected
                    torch.manual_seed(999)
                    with self.assertRaisesRegex(ValueError, "backbone does not match"):
                        evaluate(eval_args, vit_config=tiny_cfg, expected_counts=(8, 4))

                    # Matching frozen backbone succeeds end-to-end
                    torch.manual_seed(42)
                    evaluate(eval_args, vit_config=tiny_cfg, expected_counts=(8, 4))

                for fname in (
                    "roc_curve.csv",
                    "precision_recall_curve.csv",
                    "confusion_matrix.csv",
                    "predictions_navoneel.csv",
                    "summary.json",
                    "navoneel_zero_shot.png",
                ):
                    self.assertTrue((out_eval / fname).is_file(), f"Missing {fname}")

                summ = json.loads((out_eval / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summ["n_samples"], 8)
                for k in ("0.35", "0.40", "0.50"):
                    self.assertIn(k, summ["thresholds"])
        finally:
            torch.set_num_threads(prev_threads)

    def test_published_huy_week6_results_recompute_bit_exact(self) -> None:
        res_dir = REPO_ROOT / "reports/tuan6/huy_scenario_a/results"
        with (res_dir / "predictions_navoneel.csv").open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        summary = json.loads((res_dir / "summary.json").read_text(encoding="utf-8-sig"))
        verif = json.loads((res_dir / "verification.json").read_text(encoding="utf-8-sig"))

        self.assertEqual(len(rows), 253)
        y_true = np.array([int(r["true_tumor"]) for r in rows])
        p_tumor = np.array([float(r["p_tumor"]) for r in rows])
        self.assertEqual(int(y_true.sum()), 155)
        self.assertEqual(int((y_true == 0).sum()), 98)

        self.assertAlmostEqual(float(roc_auc_score(y_true, p_tumor)), summary["binary_roc_auc"], places=6)
        self.assertAlmostEqual(float(average_precision_score(y_true, p_tumor)), summary["pr_auc_ap"], places=6)
        self.assertAlmostEqual(verif["computed_again"]["roc_auc"], summary["binary_roc_auc"], places=6)

        # Verify clinical screening thresholds 0.35 / 0.40 match README disclosure
        yp_035 = (p_tumor >= 0.35).astype(int)
        self.assertEqual(int(((y_true == 1) & (yp_035 == 1)).sum()), 90)
        self.assertEqual(int(((y_true == 1) & (yp_035 == 0)).sum()), 65)
        self.assertEqual(int(((y_true == 0) & (yp_035 == 0)).sum()), 95)
        self.assertEqual(int(((y_true == 0) & (yp_035 == 1)).sum()), 3)


if __name__ == "__main__":
    unittest.main()
