"""Kiểm thử đơn vị, tích hợp đa luồng và ngoại lệ (offline) cho Backend Tuần 7 (`app/` và `eval/run_week7_backend_tests.py`)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import unittest
import warnings

import cv2
import numpy as np
import torch
from torch import nn

from app import (
    CLINICAL_DISCLAIMER,
    DATASET_PRESETS,
    AutoInferenceService,
    InferenceConfig,
    InferenceInputError,
    TumorAreaResult,
    compute_tumor_area,
    render_overlay_rgb,
    resolve_preset_medsam_lora_ckpt,
    run_auto_inference,
    sanitize_image_to_rgb,
    validate_pixel_spacing_mm,
)
from eval.run_week7_backend_tests import (
    run_edge_case_suite,
    select_ds1_test_samples,
    select_ds2_test_samples,
    select_ds3_test_samples,
    select_ds4_test_samples,
    verify_inference_contract,
)
from models.cascaded_pipeline import BrainTumorCascadedPipeline, PipelineConfig


class _DummyViT(nn.Module):
    """Mô hình ViT giả lập siêu nhẹ (offline): ảnh sáng -> Có u (Glioma), ảnh tối -> Không u."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.input_norm = "imagenet"
        self.num_classes = num_classes
        self._dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, return_dict: bool = False):
        # Ảnh đầu vào chuẩn hóa ImageNet; mức trung bình > -1.0 xem như có tín hiệu u
        b = x.shape[0]
        mean_val = x.mean(dim=(1, 2, 3))
        logits = torch.zeros((b, self.num_classes), device=x.device, dtype=torch.float32)
        for i in range(b):
            if float(mean_val[i].item()) > -0.5:
                logits[i, 0] = -4.0
                logits[i, 1] = 4.0
            else:
                logits[i, 0] = 4.0
                logits[i, 1] = -4.0
        boxes = torch.tensor([[0.25, 0.25, 0.75, 0.75]], device=x.device, dtype=torch.float32).repeat(b, 1)
        if return_dict:
            return {"logits": logits, "pred_boxes": boxes}
        return logits


class _DummyMedSAM(nn.Module):
    """Mô hình MedSAM-LoRA giả lập siêu nhẹ (offline) vẽ mặt nạ hình chữ nhật bên trong hộp lời nhắc."""

    def __init__(self):
        super().__init__()
        self._dummy = nn.Parameter(torch.zeros(1))
        self.encode_calls = 0

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        self.encode_calls += 1
        return torch.ones((x.shape[0], 4, 8, 8), device=x.device, dtype=torch.float32)

    def decode_with_embedding(
        self,
        image_embeddings: torch.Tensor,
        boxes_1024: torch.Tensor,
        points=None,
        out_size: tuple[int, int] = (1024, 1024),
        upsample: bool = True,
    ) -> torch.Tensor:
        h, w = out_size
        b = image_embeddings.shape[0]
        logits = torch.full((b, 1, h, w), -6.0, device=image_embeddings.device, dtype=torch.float32)
        for i in range(b):
            x0, y0, x1, y1 = [int(round(float(v))) for v in boxes_1024[i].detach().cpu().tolist()]
            x0 = max(0, min(x0, w - 1))
            y0 = max(0, min(y0, h - 1))
            x1 = max(x0 + 1, min(x1, w))
            y1 = max(y0 + 1, min(y1, h))
            logits[i, 0, y0:y1, x0:x1] = 6.0
        return logits


def _make_offline_service(preprocess_mode: str = "raw") -> tuple[AutoInferenceService, _DummyMedSAM]:
    vit = _DummyViT(num_classes=4)
    medsam = _DummyMedSAM()
    cfg = InferenceConfig(
        preprocess_mode=preprocess_mode,
        detection_threshold=0.35,
        prompt_mode="hybrid",
        use_fp16=False,
        enable_embedding_cache=True,
        cache_max_size=16,
    )
    pipe_cfg = cfg.to_pipeline_config()
    pipe_cfg.sam_image_size = 64  # Giữ test offline siêu nhanh
    pipe = BrainTumorCascadedPipeline(vit_model=vit, medsam_model=medsam, config=pipe_cfg, device="cpu")
    svc = AutoInferenceService(pipeline=pipe, config=cfg, preset_name="offline_test")
    return svc, medsam


class TestTumorAreaModule(unittest.TestCase):
    def test_uncalibrated_never_fabricates_mm2(self):
        mask = np.zeros((64, 64), dtype=bool)
        mask[10:20, 10:30] = True  # 10 * 20 = 200 px
        res = compute_tumor_area(mask, pixel_spacing_mm=None)
        self.assertIsInstance(res, TumorAreaResult)
        self.assertEqual(res.area_px, 200)
        self.assertIsNone(res.area_mm2)
        self.assertIsNone(res.pixel_spacing_mm)
        self.assertFalse(res.is_calibrated)
        self.assertEqual(res.image_shape, (64, 64))
        d = res.to_dict()
        self.assertEqual(d["area_px"], 200)
        self.assertIsNone(d["area_mm2"])
        # Đảm bảo tuân thủ kehoach_rutgon.pdf: không có Feret hay TBR
        self.assertFalse(hasattr(res, "feret_mm"))
        self.assertFalse(hasattr(res, "tumor_to_brain_ratio"))

    def test_isotropic_and_anisotropic_spacing(self):
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[0:10, 0:10] = 255  # 100 px
        iso = compute_tumor_area(mask, pixel_spacing_mm=0.5)
        self.assertEqual(iso.area_px, 100)
        self.assertTrue(iso.is_calibrated)
        self.assertEqual(iso.pixel_spacing_mm, (0.5, 0.5))
        self.assertAlmostEqual(iso.area_mm2, 25.0, places=6)

        aniso = compute_tumor_area(mask, pixel_spacing_mm=(0.5, 1.5))
        self.assertEqual(aniso.pixel_spacing_mm, (0.5, 1.5))
        self.assertAlmostEqual(aniso.area_mm2, 75.0, places=6)

    def test_empty_mask_and_3d_single_channel_shapes(self):
        empty = np.zeros((1, 20, 30), dtype=np.float32)
        r_uncal = compute_tumor_area(empty, pixel_spacing_mm=None)
        self.assertEqual(r_uncal.area_px, 0)
        self.assertIsNone(r_uncal.area_mm2)

        r_cal = compute_tumor_area(empty, pixel_spacing_mm=1.0)
        self.assertEqual(r_cal.area_px, 0)
        self.assertEqual(r_cal.area_mm2, 0.0)
        self.assertTrue(r_cal.is_calibrated)

        hw1 = np.zeros((16, 16, 1), dtype=np.float32)
        hw1[2:6, 2:6, 0] = 0.8
        r_thr = compute_tumor_area(hw1, threshold=0.5)
        self.assertEqual(r_thr.area_px, 16)

    def test_invalid_inputs_rejected(self):
        valid_mask = np.ones((8, 8), dtype=bool)
        for bad_sp in (0.0, -1.0, float("nan"), float("inf"), True, "1.0", (1.0,), (1.0, 2.0, 3.0), (1.0, -0.2)):
            with self.assertRaises(ValueError):
                validate_pixel_spacing_mm(bad_sp)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compute_tumor_area(np.zeros((8, 8, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            compute_tumor_area(np.zeros((0, 8), dtype=bool))
        with self.assertRaises(ValueError):
            compute_tumor_area(np.array([[1.0, float("nan")]], dtype=np.float32))
        self.assertEqual(compute_tumor_area(valid_mask, (1.0, 1.0)).area_mm2, 64.0)


class TestAutoInferenceServiceOffline(unittest.TestCase):
    def test_no_ui_framework_imports(self):
        # Đảm bảo lớp backend hoàn toàn độc lập với Gradio/Streamlit
        self.assertNotIn("gradio", sys.modules)
        self.assertNotIn("streamlit", sys.modules)
        svc, _ = _make_offline_service()
        # Chế độ tự động (Auto-Only): không phơi bày API tương tác vẽ/chọn điểm
        self.assertFalse(hasattr(svc, "resegment_with_prompt"))

    def test_tumor_and_early_exit_3panel_contract_and_cache(self):
        svc, medsam = _make_offline_service(preprocess_mode="preprocessed")
        bright = np.full((128, 128, 3), 210, dtype=np.uint8)
        dark = np.zeros((128, 128, 3), dtype=np.uint8)

        # 1. No Tumor -> Early Exit (không gọi MedSAM encode)
        r_nt = svc.safe_predict_image(dark)
        self.assertTrue(r_nt.ok)
        self.assertEqual(verify_inference_contract(r_nt, expected_spacing_mm=None), [])
        assert r_nt.result is not None
        self.assertTrue(r_nt.result.early_exit)
        self.assertFalse(r_nt.result.has_tumor)
        self.assertEqual(r_nt.result.area.area_px, 0)
        self.assertIsNone(r_nt.result.area.area_mm2)
        self.assertTrue(np.array_equal(r_nt.result.overlay_rgb, r_nt.result.original_rgb))
        self.assertEqual(medsam.encode_calls, 0)

        # 2. Tumor (Cold Miss) với pixel_spacing_mm=(0.5, 1.0)
        r_t1 = svc.safe_predict_image(bright, pixel_spacing_mm=(0.5, 1.0))
        self.assertTrue(r_t1.ok)
        self.assertEqual(verify_inference_contract(r_t1, expected_spacing_mm=(0.5, 1.0)), [])
        assert r_t1.result is not None
        self.assertFalse(r_t1.result.early_exit)
        self.assertTrue(r_t1.result.has_tumor)
        self.assertGreater(r_t1.result.area.area_px, 0)
        self.assertAlmostEqual(r_t1.result.area.area_mm2, r_t1.result.area.area_px * 0.5, places=4)
        self.assertFalse(r_t1.result.cache_hit)
        self.assertEqual(medsam.encode_calls, 1)
        self.assertFalse(np.array_equal(r_t1.result.overlay_rgb, r_t1.result.original_rgb))
        self.assertEqual(r_t1.result.disclaimer, CLINICAL_DISCLAIMER)

        # 3. Tumor (Warm Cache Hit) — không gọi lại encode_image
        r_t2 = svc.safe_predict_image(bright, pixel_spacing_mm=(0.5, 1.0))
        self.assertTrue(r_t2.ok)
        assert r_t2.result is not None
        self.assertTrue(r_t2.result.cache_hit)
        self.assertEqual(medsam.encode_calls, 1)
        self.assertEqual(r_t2.result.area.area_px, r_t1.result.area.area_px)

    def test_thread_safety_concurrent_requests(self):
        svc, _ = _make_offline_service(preprocess_mode="raw")
        imgs = [
            np.full((96, 96, 3), 200, dtype=np.uint8),
            np.zeros((96, 96, 3), dtype=np.uint8),
            np.full((96, 96, 3), 180, dtype=np.uint8),
            np.zeros((96, 96, 3), dtype=np.uint8),
        ]

        def _worker(idx: int):
            resp = run_auto_inference(imgs[idx % len(imgs)], service=svc)
            return resp.ok, resp.result.has_tumor if resp.result else None

        with ThreadPoolExecutor(max_workers=4) as pool:
            outs = list(pool.map(_worker, range(12)))
        self.assertEqual(len(outs), 12)
        for idx, (ok, has_t) in enumerate(outs):
            self.assertTrue(ok)
            self.assertEqual(has_t, (idx % 2 == 0))

    def test_edge_case_suite_passes_offline(self):
        svc, _ = _make_offline_service(preprocess_mode="raw")
        rows = run_edge_case_suite(svc)
        self.assertGreaterEqual(len(rows), 14)
        failed = [r for r in rows if not r["passed"]]
        self.assertEqual(failed, [], f"Failed edge cases: {failed}")

    def test_sanitize_image_strict_finite_and_unicode_file(self):
        arr = np.zeros((32, 32, 3), dtype=np.float32)
        arr[0, 0, 0] = np.nan
        with self.assertRaises(InferenceInputError) as ctx:
            sanitize_image_to_rgb(arr, strict_finite=True)
        self.assertEqual(ctx.exception.code, "NON_FINITE_IMAGE")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            rgb, warns = sanitize_image_to_rgb(arr, strict_finite=False)
        self.assertEqual(rgb.shape, (32, 32, 3))
        self.assertEqual(len(caught), 0)
        self.assertGreaterEqual(len(warns), 1)

        svc, _ = _make_offline_service(preprocess_mode="preprocessed")
        with tempfile.TemporaryDirectory() as td:
            uni_path = Path(td) / "ảnh_MRI_bệnh_nhân_01.png"
            ok_enc, enc = cv2.imencode(".png", np.full((64, 64, 3), 200, dtype=np.uint8))
            self.assertTrue(ok_enc)
            enc.tofile(str(uni_path))
            resp = run_auto_inference(uni_path, service=svc)
            self.assertTrue(resp.ok)
            assert resp.result is not None
            self.assertTrue(resp.result.has_tumor)

    def test_yaml_config_and_presets_registry(self):
        cfg = InferenceConfig.from_yaml("configs/default.yaml")
        self.assertEqual(cfg.detection_threshold, 0.35)
        self.assertEqual(cfg.prompt_mode, "hybrid")
        self.assertEqual(set(DATASET_PRESETS.keys()), {"brisc2025", "indk214", "navoneel", "brats2020"})

    def test_brats2020_lora_auto_detection(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_root = Path(td)
            self.assertIsNone(resolve_preset_medsam_lora_ckpt("brats2020", root=tmp_root))
            cand = tmp_root / "checkpoints/tuan4/bao/best_medsam_lora.pt"
            cand.parent.mkdir(parents=True, exist_ok=True)
            cand.write_bytes(b"stub")
            resolved = resolve_preset_medsam_lora_ckpt("brats2020", root=tmp_root)
            self.assertEqual(resolved, cand)

    def test_render_overlay_rgb_preserves_shape_and_colors(self):
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=bool)
        mask[8:24, 8:24] = True
        ov = render_overlay_rgb(rgb, mask, box_orig=[6, 6, 26, 26], point_coords_orig=[[16, 16]], point_labels=[1])
        self.assertEqual(ov.shape, (32, 32, 3))
        self.assertEqual(ov.dtype, np.uint8)
        self.assertGreater(int(ov[12, 12, 0]), 0)


class TestAntiLeakageSelectors(unittest.TestCase):
    def test_all_four_dataset_selectors_return_10_real_files(self):
        root = Path(".").resolve()
        if not (root / "dataset/ds3_annotations.json").exists():
            self.skipTest("Local dataset files not present in this environment")
        for fn, name in (
            (select_ds1_test_samples, "ds1"),
            (select_ds2_test_samples, "ds2"),
            (select_ds3_test_samples, "ds3"),
            (select_ds4_test_samples, "ds4"),
        ):
            samples = fn(root, n=10)
            self.assertEqual(len(samples), 10, f"{name} expected 10 samples")
            n_t = sum(1 for s in samples if s["true_tumor"])
            n_nt = sum(1 for s in samples if not s["true_tumor"])
            self.assertGreater(n_t, 0, f"{name} must include tumor samples")
            self.assertGreater(n_nt, 0, f"{name} must include no_tumor samples")
            for s in samples:
                self.assertTrue(Path(s["img_path"]).exists(), f"Missing image {s['img_path']}")


if __name__ == "__main__":
    unittest.main()
