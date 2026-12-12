"""Kiểm thử đơn vị Tuần 6 (Nguyễn Thanh Hải): Bilateral Symmetry Filtering & Phân tích Failure Cases 4 bộ dữ liệu."""
from __future__ import annotations

import csv
import re
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from eval.analyze_week6_failure_hai import run_analysis
from utils.symmetry_filter import (
    SymmetryFilterConfig,
    apply_bilateral_symmetry_filter,
    compute_asymmetry_map,
    compute_mri_quality_metrics,
    estimate_midline_axis,
)


def _synthetic_brain_phantom(
    size: int = 160,
    shift_x: float = 0.0,
    tilt_deg: float = 0.0,
    unilateral_tumor: bool = False,
    midline_tumor: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Tạo lát cắt MRI tổng hợp có hộp sọ, não thất đối xứng và tùy chọn khối u."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx0, cy0 = size * 0.5 + shift_x, size * 0.5
    skull = (((xx - cx0) / (size * 0.36)) ** 2 + ((yy - cy0) / (size * 0.43)) ** 2) <= 1.0
    brain = np.where(skull, 0.40, 0.02).astype(np.float32)

    # Não thất bên & đám rối màng mạch đối xứng hai bán cầu
    vent_l = np.exp(-(((xx - (cx0 - 11)) / 5.0) ** 2 + ((yy - (cy0 - 5)) / 13.0) ** 2))
    vent_r = np.exp(-(((xx - (cx0 + 11)) / 5.0) ** 2 + ((yy - (cy0 - 5)) / 13.0) ** 2))
    chor_l = np.exp(-(((xx - (cx0 - 13)) / 3.8) ** 2 + ((yy - (cy0 + 4)) / 3.8) ** 2))
    chor_r = np.exp(-(((xx - (cx0 + 13)) / 3.8) ** 2 + ((yy - (cy0 + 4)) / 3.8) ** 2))
    brain = np.clip(brain - 0.16 * (vent_l + vent_r) + 0.30 * (chor_l + chor_r), 0.0, 1.0) * skull

    sal = np.zeros_like(brain)
    if unilateral_tumor:
        tumor = 0.50 * np.exp(-(((xx - (cx0 + 18)) / 9.5) ** 2 + ((yy - (cy0 - 4)) / 10.0) ** 2))
        brain = np.clip(brain + tumor, 0.0, 1.0) * skull
        sal = np.exp(-(((xx - (cx0 + 18)) / 10.0) ** 2 + ((yy - (cy0 - 4)) / 10.0) ** 2))
    elif midline_tumor:
        tumor = 0.50 * np.exp(-(((xx - cx0) / 7.5) ** 2 + ((yy - (cy0 + 10)) / 7.5) ** 2))
        brain = np.clip(brain + tumor, 0.0, 1.0) * skull
        sal = np.exp(-(((xx - cx0) / 9.0) ** 2 + ((yy - (cy0 + 10)) / 9.0) ** 2))
    else:
        # Saliency giả bắt nhầm vùng đám rối màng mạch đối xứng bên trái + lan nhẹ bên phải
        sal = np.clip(
            0.95 * np.exp(-(((xx - (cx0 - 13)) / 8.0) ** 2 + ((yy - (cy0 + 4)) / 8.0) ** 2))
            + 0.35 * np.exp(-(((xx - (cx0 + 13)) / 8.0) ** 2 + ((yy - (cy0 + 4)) / 8.0) ** 2)),
            0.0,
            1.0,
        )

    if abs(tilt_deg) > 1e-3:
        m_rot = cv2.getRotationMatrix2D((size * 0.5, size * 0.5), float(tilt_deg), 1.0)
        brain = cv2.warpAffine(brain, m_rot, (size, size), flags=cv2.INTER_LINEAR)
        sal = cv2.warpAffine(sal, m_rot, (size, size), flags=cv2.INTER_LINEAR)

    return brain.astype(np.float32), sal.astype(np.float32)


class TestBilateralSymmetryAndWeek6Failure(unittest.TestCase):
    def test_midline_estimation_recovers_shifted_axis(self) -> None:
        img, _ = _synthetic_brain_phantom(size=160, shift_x=8.0, tilt_deg=0.0)
        mx, _, ang = estimate_midline_axis(img, max_shift_frac=0.15, max_angle_deg=4.0)
        self.assertLess(abs(mx - 88.0), 4.0)
        self.assertLess(abs(ang), 3.5)

    def test_bilateral_filter_suppresses_symmetric_fp_hotspot(self) -> None:
        img, sal = _synthetic_brain_phantom(size=160, unilateral_tumor=False)
        filtered, asym_map, diag = apply_bilateral_symmetry_filter(img, sal)
        self.assertGreater(diag.global_symmetry_corr, 0.85)
        self.assertGreaterEqual(diag.peak_suppression_ratio, 0.55)
        self.assertTrue(diag.is_bilateral_fp_suspect)
        self.assertLess(float(filtered.max()), float(sal.max()) * 0.5)
        self.assertEqual(asym_map.shape, img.shape)

    def test_bilateral_filter_preserves_unilateral_periventricular_tumor(self) -> None:
        img, sal = _synthetic_brain_phantom(size=160, unilateral_tumor=True)
        filtered, _, diag = apply_bilateral_symmetry_filter(img, sal)
        self.assertFalse(diag.is_bilateral_fp_suspect)
        self.assertGreater(diag.roi_mean_asymmetry, 0.30)
        self.assertGreater(diag.saliency_energy_retained, 0.65)
        self.assertGreater(float(filtered.max()), 0.70)

    def test_midline_guard_protects_pituitary_vs_unguarded_limitation(self) -> None:
        img, sal = _synthetic_brain_phantom(size=160, midline_tumor=True)
        f_guard, _, d_guard = apply_bilateral_symmetry_filter(
            img, sal, SymmetryFilterConfig(enable_midline_guard=True)
        )
        f_noguard, _, d_noguard = apply_bilateral_symmetry_filter(
            img, sal, SymmetryFilterConfig(enable_midline_guard=False)
        )
        self.assertTrue(d_guard.used_midline_guard)
        self.assertFalse(d_guard.is_bilateral_fp_suspect)
        self.assertGreater(float(f_guard.max()), 0.70)
        # Khi tắt Midline Guard, u đối xứng trực tâm đường giữa bị triệt tiêu (minh họa giới hạn kỹ thuật)
        self.assertGreater(d_noguard.peak_suppression_ratio, d_guard.peak_suppression_ratio + 0.35)
        self.assertLess(float(f_noguard.max()), float(f_guard.max()))

    def test_mri_quality_metrics_detect_motion_blur_and_ghosting(self) -> None:
        sharp_img, _ = _synthetic_brain_phantom(size=160, unilateral_tumor=True)
        # Mô phỏng nhiễu chuyển động theo trục pha (motion blur ngang + ghosting ngoài sọ)
        kernel = np.zeros((1, 15), dtype=np.float32)
        kernel[0, :] = 1.0 / 15.0
        blurred = cv2.filter2D(sharp_img, -1, kernel)
        ghost = np.roll(blurred, 52, axis=1) * 0.30 + np.roll(blurred, -52, axis=1) * 0.25
        motion_img = np.clip(blurred + np.where(sharp_img < 0.05, ghost, 0.0), 0.0, 1.0)

        q_sharp = compute_mri_quality_metrics(sharp_img)
        q_motion = compute_mri_quality_metrics(motion_img)
        self.assertGreater(q_sharp.laplacian_var, q_motion.laplacian_var * 2.0)
        self.assertGreater(q_sharp.tenengrad, q_motion.tenengrad * 1.5)
        self.assertGreater(q_motion.ghosting_ratio, q_sharp.ghosting_ratio + 0.03)
        self.assertGreater(q_sharp.blur_motion_score, q_motion.blur_motion_score)

    def test_asymmetry_map_returns_consistent_shapes(self) -> None:
        img, _ = _synthetic_brain_phantom(size=128, unilateral_tumor=True)
        res = compute_asymmetry_map(img)
        self.assertEqual(res["asymmetry_map"].shape, (128, 128))
        self.assertEqual(res["signed_pos_map"].shape, (128, 128))
        self.assertTrue(0.0 <= float(res["asymmetry_map"].max()) <= 1.0)

    def test_week6_offline_analysis_on_repo_outputs(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "reports" / "tuan6" / "hai"
            fig_dir = tmp_path / "image" / "tuan6" / "hai"
            summary = run_analysis(repo_root=repo_root, out_dir=out_dir, fig_dir=fig_dir, with_images=False)

            self.assertEqual(summary["total_samples_audited"], 8689)
            datasets = [r["dataset"] for r in summary["dataset_taxonomy"]]
            self.assertEqual(datasets, ["DS1_Navoneel", "DS2_indk214", "DS3_BRISC2025", "DS4_BraTS2020"])

            for fname in (
                "failure_4datasets_taxonomy.csv",
                "failure_tumor_size_stratification.csv",
                "failure_spatial_midline_analysis.csv",
                "failure_top_cases_by_category.csv",
                "week6_failure_summary.json",
                "BAO_CAO_TUAN6_HAI.md",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"Thiếu file {fname}")

            for fig_name in (
                "fig1_4datasets_failure_taxonomy.png",
                "fig2_tiny_vs_midline_quantitative.png",
                "fig3_bilateral_symmetry_concept_and_demo.png",
            ):
                self.assertTrue((fig_dir / fig_name).is_file(), f"Thiếu biểu đồ {fig_name}")

            # Kiểm chứng toàn bộ ảnh nhúng trong Markdown tồn tại và mọi dataset đều có top failure cases
            md_text = (out_dir / "BAO_CAO_TUAN6_HAI.md").read_text(encoding="utf-8")
            img_links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md_text)
            self.assertEqual(len(img_links), 3)
            for rel in img_links:
                self.assertTrue((out_dir / rel).is_file(), f"Broken image link {rel}")

            with (out_dir / "failure_top_cases_by_category.csv").open("r", encoding="utf-8-sig") as fh:
                top_rows = list(csv.DictReader(fh))
            self.assertEqual({r["dataset"] for r in top_rows}, set(datasets))
            self.assertIn("TINY_TUMOR", {r["target_group"] for r in top_rows})
            self.assertIn("PERIVENTRICULAR_MIDLINE", {r["target_group"] for r in top_rows})
            self.assertIn("MOTION_BLUR_OR_BOUNDARY", {r["target_group"] for r in top_rows})


if __name__ == "__main__":
    unittest.main()
