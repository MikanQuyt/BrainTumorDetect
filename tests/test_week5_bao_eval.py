"""Unit tests cho pipeline Kiểm thử End-to-End BraTS2020 & Hardware Profiling FP16 — Tuần 5 (Lâm Gia Bảo)."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.eval_week5_bao import (  # noqa: E402
    compute_parameter_profile,
    plot_week5_figures,
    render_week5_bao_report,
    summarize_end_to_end,
)


class _DummyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(10))

    def param_counts(self):
        return {
            "total": 86597319,
            "trainable": 798663,
            "lora_params": 294912,
            "head_params": 1538,
            "box_head_params": 502213,
        }


class _DummyMedSAM(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(10))

    def param_counts(self):
        return {
            "total": 94030384,
            "trainable": 4353252,
            "lora_params": 294912,
            "mask_decoder_params": 4058340,
            "image_encoder_frozen_params": 89670912,
        }


class _DummyPipe:
    def __init__(self):
        self.vit_model = _DummyViT()
        self.medsam_model = _DummyMedSAM()

    def param_profile(self):
        return {
            "vit": self.vit_model.param_counts(),
            "medsam": self.medsam_model.param_counts(),
        }


class TestWeek5BaoEval(unittest.TestCase):
    def test_summarize_end_to_end_and_parameter_profile_and_report(self):
        rows = [
            {
                "sample_idx": 0, "case_id": "BraTS20_Training_001", "slice": 50,
                "gt_tumor": 1, "tumor_prob": 0.92, "pred_tumor": 1, "early_exit": 0,
                "box_iou": 0.78, "raw_dice": 0.85, "post_dice": 0.87,
                "raw_iou": 0.75, "post_iou": 0.77,
                "raw_hd95_mm": 5.2, "post_hd95_mm": 4.8, "post_hd95_1024": 20.5,
                "pred_mask_px": 1200, "gt_mask_px": 1180, "latency_ms": 88.5,
                "rel_img_path": "images/BraTS20_Training_001_z050.png",
            },
            {
                "sample_idx": 1, "case_id": "BraTS20_Training_002", "slice": 60,
                "gt_tumor": 1, "tumor_prob": 0.88, "pred_tumor": 1, "early_exit": 0,
                "box_iou": 0.72, "raw_dice": 0.81, "post_dice": 0.83,
                "raw_iou": 0.69, "post_iou": 0.71,
                "raw_hd95_mm": 6.0, "post_hd95_mm": 5.5, "post_hd95_1024": 23.4,
                "pred_mask_px": 950, "gt_mask_px": 980, "latency_ms": 91.0,
                "rel_img_path": "images/BraTS20_Training_002_z060.png",
            },
            {
                "sample_idx": 2, "case_id": "BraTS20_Training_001", "slice": 15,
                "gt_tumor": 0, "tumor_prob": 0.05, "pred_tumor": 0, "early_exit": 1,
                "box_iou": float("nan"), "raw_dice": 1.0, "post_dice": 1.0,
                "raw_iou": 1.0, "post_iou": 1.0,
                "raw_hd95_mm": 0.0, "post_hd95_mm": 0.0, "post_hd95_1024": 0.0,
                "pred_mask_px": 0, "gt_mask_px": 0, "latency_ms": 8.2,
                "rel_img_path": "images/BraTS20_Training_001_z015.png",
            },
            {
                "sample_idx": 3, "case_id": "BraTS20_Training_002", "slice": 18,
                "gt_tumor": 0, "tumor_prob": 0.12, "pred_tumor": 0, "early_exit": 1,
                "box_iou": float("nan"), "raw_dice": 1.0, "post_dice": 1.0,
                "raw_iou": 1.0, "post_iou": 1.0,
                "raw_hd95_mm": 0.0, "post_hd95_mm": 0.0, "post_hd95_1024": 0.0,
                "pred_mask_px": 0, "gt_mask_px": 0, "latency_ms": 7.9,
                "rel_img_path": "images/BraTS20_Training_002_z018.png",
            },
        ]

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            e2e_sum, case_rows = summarize_end_to_end(rows, out_dir, tau=0.35, n_boot=200)
            self.assertEqual(len(case_rows), 2)
            self.assertAlmostEqual(e2e_sum["stage1_detection"]["accuracy"], 1.0)
            self.assertAlmostEqual(e2e_sum["stage1_detection"]["early_exit_rate_all"], 0.5)
            self.assertAlmostEqual(e2e_sum["case_level_detected_tp"]["post_dice"]["mean"], 0.85, places=4)

            p_prof = compute_parameter_profile(
                _DummyPipe(),
                {"vit": {"ckpt_bytes": 3_220_000}, "medsam_lora_bytes": 17_470_000},
                out_dir,
            )
            self.assertEqual(len(p_prof["rows"]), 4)
            self.assertEqual(p_prof["rows"][2]["total_params"], 86597319 + 94030384)

            ablation = [
                {"prompt_mode": "box", "box_padding": 0.0, "n_samples": 20, "raw_dice_mean": 0.84, "post_dice_mean": 0.85, "delta_post_dice": 0.01, "post_iou_mean": 0.75, "post_hd95_1024_mean": 22.0},
                {"prompt_mode": "hybrid", "box_padding": 0.0, "n_samples": 20, "raw_dice_mean": 0.75, "post_dice_mean": 0.76, "delta_post_dice": 0.01, "post_iou_mean": 0.65, "post_hd95_1024_mean": 29.0},
            ]
            hw_mock = {
                "gpu_name": "Mock GPU",
                "gpu_total_vram_mb": 8192.0,
                "fp16_vs_fp32_mean_abs_dice_diff": 0.0001,
                "fp16_vs_fp32_max_abs_dice_diff": 0.0005,
                "vram_reduction_pure_fp16_vs_fp32_pct": 42.5,
                "parameter_profile": p_prof,
                "modes": [
                    {"mode": "1. FP32 Baseline", "precision": "FP32", "n_slices": 10, "mean_ms": 180.0, "sd_ms": 5.0, "median_ms": 179.0, "p95_ms": 190.0, "fps": 5.5, "sec_per_155_vol": 27.9, "speedup_vs_fp32": 1.0, "static_vram_mb": 720.0, "peak_allocated_vram_mb": 1450.0, "peak_reserved_vram_mb": 1600.0},
                    {"mode": "2. AMP FP16 Unmerged", "precision": "AMP FP16", "n_slices": 10, "mean_ms": 92.0, "sd_ms": 3.0, "median_ms": 91.0, "p95_ms": 97.0, "fps": 10.8, "sec_per_155_vol": 14.3, "speedup_vs_fp32": 1.96, "static_vram_mb": 720.0, "peak_allocated_vram_mb": 1020.0, "peak_reserved_vram_mb": 1200.0},
                    {"mode": "3. AMP FP16 Merged", "precision": "AMP FP16", "n_slices": 10, "mean_ms": 88.0, "sd_ms": 3.0, "median_ms": 87.0, "p95_ms": 93.0, "fps": 11.4, "sec_per_155_vol": 13.6, "speedup_vs_fp32": 2.05, "static_vram_mb": 718.0, "peak_allocated_vram_mb": 1010.0, "peak_reserved_vram_mb": 1200.0},
                    {"mode": "4. Pure FP16 Weights", "precision": "FP16 Weights", "n_slices": 10, "mean_ms": 85.0, "sd_ms": 2.5, "median_ms": 84.5, "p95_ms": 90.0, "fps": 11.8, "sec_per_155_vol": 13.2, "speedup_vs_fp32": 2.12, "static_vram_mb": 360.0, "peak_allocated_vram_mb": 830.0, "peak_reserved_vram_mb": 980.0},
                ],
                "stage_breakdown_fp16": [
                    {"stage": "preprocess", "tumor_mean_ms": 1.2, "tumor_median_ms": 1.1, "tumor_p95_ms": 1.6, "tumor_share_pct": 1.4, "early_exit_mean_ms": 1.2, "early_exit_share_pct": 15.0},
                    {"stage": "stage1_classify", "tumor_mean_ms": 6.8, "tumor_median_ms": 6.7, "tumor_p95_ms": 7.5, "tumor_share_pct": 7.7, "early_exit_mean_ms": 6.8, "early_exit_share_pct": 85.0},
                    {"stage": "stage2_encode", "tumor_mean_ms": 74.0, "tumor_median_ms": 73.8, "tumor_p95_ms": 76.0, "tumor_share_pct": 84.1, "early_exit_mean_ms": 0.0, "early_exit_share_pct": 0.0},
                    {"stage": "stage2_decode", "tumor_mean_ms": 3.5, "tumor_median_ms": 3.4, "tumor_p95_ms": 4.1, "tumor_share_pct": 4.0, "early_exit_mean_ms": 0.0, "early_exit_share_pct": 0.0},
                    {"stage": "postprocess", "tumor_mean_ms": 2.5, "tumor_median_ms": 2.4, "tumor_p95_ms": 3.0, "tumor_share_pct": 2.8, "early_exit_mean_ms": 0.0, "early_exit_share_pct": 0.0},
                    {"stage": "total", "tumor_mean_ms": 88.0, "tumor_median_ms": 87.5, "tumor_p95_ms": 92.0, "tumor_share_pct": 100.0, "early_exit_mean_ms": 8.0, "early_exit_share_pct": 100.0},
                ],
            }

            fig_dir = out_dir / "figures"
            plot_week5_figures(e2e_sum, ablation, hw_mock, out_dir / "e2e_threshold_sweep.csv", None, fig_dir)
            self.assertTrue((fig_dir / "fig1_e2e_brats2020_overview.png").exists())
            self.assertTrue((fig_dir / "fig2_fp16_hardware_profiling.png").exists())
            self.assertTrue((fig_dir / "fig3_threshold_tradeoff_curve.png").exists())

            rep_path = out_dir / "BAO_CAO_TUAN5_BAO.md"
            render_week5_bao_report(e2e_sum, ablation, hw_mock, None, rep_path)
            self.assertTrue(rep_path.exists())
            txt = rep_path.read_text(encoding="utf-8")
            self.assertIn("Hardware Profiling", txt)
            self.assertIn("85.00%", txt)


if __name__ == "__main__":
    unittest.main()
