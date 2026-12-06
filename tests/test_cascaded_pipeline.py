"""Unit tests cho Tuần 5: Pipeline hợp nhất 2 nhánh, ngắt sớm No Tumor, hậu xử lý hình thái học, FP16 và Image Embedding Caching."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from engine.infer_pipeline import run_benchmark, save_pipeline_visual
from models.cascaded_pipeline import BrainTumorCascadedPipeline, ImageEmbeddingCache, PipelineConfig
from models.medsam_lora import MedSamLoRA
from tests.test_bao_week4 import _MiniSAM
from utils.postprocess import (
    PostProcessConfig,
    map_box_to_original,
    map_mask_to_original,
    morphological_postprocess,
)


class _StubViTClassifier(nn.Module):
    """Mô hình ViT-LoRA giả lập kiểm soát được xác suất có u và nhánh box_head."""

    def __init__(self, logits_vec: list[float], with_box_head: bool = True):
        super().__init__()
        self.input_norm = "imagenet"
        self.num_classes = len(logits_vec)
        self.register_buffer("_fixed_logits", torch.tensor([logits_vec], dtype=torch.float32))
        self.with_box_head = with_box_head
        self.calls = 0

    def forward(self, x: torch.Tensor, **kwargs) -> dict[str, torch.Tensor]:
        self.calls += 1
        bs = x.shape[0]
        logits = self._fixed_logits.expand(bs, -1).to(x.device)
        out = {"logits": logits}
        if self.with_box_head:
            box = torch.tensor([[0.25, 0.25, 0.70, 0.70]], dtype=torch.float32, device=x.device).expand(bs, -1)
            out["pred_boxes"] = box
        return out


class _CountingMedSamLoRA(MedSamLoRA):
    """Bọc MedSamLoRA để đếm chính xác số lần chạy Image Encoder và Mask Decoder."""

    def __init__(self, sam_model: nn.Module, lora_r: int = 4):
        super().__init__(sam_model, lora_r=lora_r, lora_alpha=8.0, lora_dropout=0.0)
        self.encode_calls = 0
        self.decode_calls = 0

    def encode_image(self, images_1024: torch.Tensor) -> torch.Tensor:
        self.encode_calls += 1
        return super().encode_image(images_1024)

    def decode_with_embedding(self, image_embeddings, boxes_1024, points=None, out_size=(1024, 1024), upsample=True):
        self.decode_calls += 1
        return super().decode_with_embedding(image_embeddings, boxes_1024, points=points, out_size=out_size, upsample=upsample)


def _make_synthetic_mri(h: int = 128, w: int = 128, with_bright_tumor: bool = True) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:h, :w]
    brain = ((xx - w / 2) / (w * 0.35)) ** 2 + ((yy - h / 2) / (h * 0.38)) ** 2 <= 1.0
    img[brain] = 110
    if with_bright_tumor:
        tumor = (xx - int(w * 0.52)) ** 2 + (yy - int(h * 0.48)) ** 2 <= (min(h, w) * 0.11) ** 2
        img[tumor] = 230
    return img


class TestPostProcessAndGeometry(unittest.TestCase):
    def test_morphological_postprocess_fills_hole_and_removes_islands(self):
        mask = np.zeros((128, 128), dtype=bool)
        # Khối u chính có lỗ rỗng ở tâm
        mask[30:90, 35:95] = True
        mask[52:68, 57:73] = False
        # Đốm nhiễu rời rạc ngoài khối u
        mask[5:10, 5:10] = True
        mask[110:115, 110:116] = True

        cleaned = morphological_postprocess(
            mask,
            config=PostProcessConfig(opening_kernel=5, closing_kernel=5, fill_holes=True, min_area_px=32, keep_largest_only=True),
            prompt_box=(28.0, 28.0, 96.0, 96.0),
        )
        # Lỗ hoại tử ở tâm đã được lấp kín
        self.assertTrue(bool(cleaned[60, 65]))
        # Hai đốm nhiễu rời rạc đã bị xóa sạch
        self.assertFalse(bool(cleaned[7, 7]))
        self.assertFalse(bool(cleaned[112, 112]))

    def test_morphological_postprocess_preserves_tiny_tumor_against_over_erosion(self):
        mask = np.zeros((64, 64), dtype=bool)
        mask[28:31, 28:31] = True  # 9 pixel rất nhỏ
        cleaned = morphological_postprocess(mask, PostProcessConfig(opening_kernel=7, closing_kernel=3, min_area_px=32))
        self.assertTrue(bool(cleaned.any()))

    def test_map_mask_and_box_back_to_original_shape(self):
        crop_box = (20, 10, 100, 110)  # width=80, height=100
        crop_mask = np.zeros((64, 64), dtype=bool)
        crop_mask[16:48, 16:48] = True
        orig_mask = map_mask_to_original(crop_mask, crop_box, orig_shape=(140, 130))
        self.assertEqual(orig_mask.shape, (140, 130))
        self.assertFalse(bool(orig_mask[:10, :].any()))
        self.assertFalse(bool(orig_mask[:, :20].any()))
        self.assertTrue(bool(orig_mask[60, 60]))

        box_orig = map_box_to_original([0.0, 0.0, 64.0, 64.0], crop_box, src_size=(64, 64))
        np.testing.assert_allclose(box_orig, np.array([20.0, 10.0, 100.0, 110.0], dtype=np.float32), atol=1e-4)


class TestImageEmbeddingCache(unittest.TestCase):
    def test_lru_hit_miss_and_eviction(self):
        cache = ImageEmbeddingCache(max_size=2, store_on_cpu=True)
        t1, t2, t3 = torch.ones(1, 4, 2, 2), torch.full((1, 4, 2, 2), 2.0), torch.full((1, 4, 2, 2), 3.0)

        self.assertIsNone(cache.get("k1", "cpu"))
        cache.put("k1", t1)
        cache.put("k2", t2)
        got = cache.get("k1", "cpu")  # k1 trở thành mới nhất, k2 là cũ nhất
        self.assertIsNotNone(got)
        cache.put("k3", t3)           # đẩy k2 ra khỏi cache

        self.assertIsNone(cache.get("k2", "cpu"))
        self.assertIsNotNone(cache.get("k1", "cpu"))
        self.assertIsNotNone(cache.get("k3", "cpu"))
        st = cache.stats()
        self.assertEqual(st["size"], 2)
        self.assertEqual(st["hits"], 3)
        self.assertEqual(st["misses"], 2)


class TestBrainTumorCascadedPipeline(unittest.TestCase):
    def _build_pipeline(self, logits_vec: list[float], merge_lora: bool = False) -> tuple[BrainTumorCascadedPipeline, _CountingMedSamLoRA]:
        torch.manual_seed(42)
        vit = _StubViTClassifier(logits_vec=logits_vec, with_box_head=True)
        sam = _MiniSAM(dim=32, depth=4, out_ch=16, grid=16)
        medsam = _CountingMedSamLoRA(sam, lora_r=4)
        cfg = PipelineConfig(
            sam_image_size=64,
            detection_threshold=0.35,
            use_fp16=True,
            enable_embedding_cache=True,
            cache_max_size=8,
            merge_lora_weights=merge_lora,
            postprocess=PostProcessConfig(opening_kernel=3, closing_kernel=3, min_area_px=4),
        )
        pipe = BrainTumorCascadedPipeline(vit_model=vit, medsam_model=medsam, config=cfg, device="cpu")
        return pipe, medsam

    def test_early_exit_skips_medsam_when_no_tumor(self):
        # Lớp 0 (No Tumor) có xác suất ~0.98 -> P(Tumor) ~0.02 < 0.35
        pipe, medsam = self._build_pipeline([4.0, 0.0, 0.0, 0.0])
        img = _make_synthetic_mri(128, 128, with_bright_tumor=False)
        res = pipe.predict(img, input_color="rgb", return_prob_map=True)

        self.assertFalse(res.has_tumor)
        self.assertTrue(res.early_exit)
        self.assertEqual(res.pred_label, "No Tumor")
        self.assertEqual(medsam.encode_calls, 0)
        self.assertEqual(medsam.decode_calls, 0)
        self.assertEqual(res.final_mask_orig.shape, (128, 128))
        self.assertFalse(bool(res.final_mask_orig.any()))
        self.assertEqual(res.timings_ms["stage2_encode"], 0.0)

    def test_tumor_pipeline_runs_hybrid_prompt_embedding_cache_and_resegment(self):
        # Lớp 1 (Glioma) có xác suất rất cao -> chạy đủ 2 nhánh
        pipe, medsam = self._build_pipeline([-2.0, 5.0, 0.0, 0.0])
        img = _make_synthetic_mri(128, 128, with_bright_tumor=True)

        # Lượt 1: Cold miss -> chạy image_encoder đúng 1 lần
        res1 = pipe.predict(img, input_color="rgb", prompt_mode="hybrid", return_cropped=True)
        self.assertTrue(res1.has_tumor)
        self.assertFalse(res1.early_exit)
        self.assertEqual(res1.pred_label, "Glioma")
        self.assertEqual(res1.prompt_mode_used, "hybrid")
        self.assertFalse(res1.cache_hit)
        self.assertIsNotNone(res1.box_orig)
        self.assertIsNotNone(res1.point_coords_orig)
        self.assertEqual(medsam.encode_calls, 1)
        self.assertEqual(medsam.decode_calls, 1)

        # Lượt 2 trên cùng ảnh (đổi prompt sang box-only): Cache Hit -> KHÔNG chạy lại image_encoder
        res2 = pipe.predict(img, input_color="rgb", prompt_mode="box")
        self.assertTrue(res2.cache_hit)
        self.assertEqual(medsam.encode_calls, 1)
        self.assertEqual(medsam.decode_calls, 2)

        # Lượt 3 dùng resegment_with_prompt (hộp tùy chỉnh): tiếp tục Cache Hit
        res3 = pipe.resegment_with_prompt(
            img,
            box_orig=[30.0, 30.0, 95.0, 95.0],
            point_coords_orig=[[64.0, 64.0]],
            point_labels=[1],
        )
        self.assertTrue(res3.cache_hit)
        self.assertEqual(medsam.encode_calls, 1)
        self.assertEqual(medsam.decode_calls, 3)

        # Kiểm tra xuất ảnh trực quan 5 cột & benchmark chạy không lỗi
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            vis_p = out_dir / "vis.png"
            save_pipeline_visual(img, res1, vis_p)
            self.assertTrue(vis_p.exists())

            bench = run_benchmark(
                pipe,
                samples=[{"key": "s0", "rgb": img, "gt_mask": np.zeros((128, 128), dtype=bool)}],
                out_dir=out_dir,
                warmup=1,
            )
            self.assertTrue((out_dir / "benchmark_summary.json").exists())
            self.assertTrue((out_dir / "benchmark_summary.csv").exists())
            self.assertEqual(bench["embedding_cache_warm_hit"]["cache_stats"]["hits"], 1)

    def test_merge_lora_for_inference_matches_unmerged_output(self):
        torch.manual_seed(123)
        sam = _MiniSAM(dim=32, depth=4, out_ch=16, grid=16)
        model = MedSamLoRA(sam, lora_r=4, lora_alpha=8.0, lora_dropout=0.0)
        # Đặt trọng số B khác 0 để ΔW thực sự khác 0
        for name, p in model.named_parameters():
            if "lora_B" in name:
                nn.init.normal_(p, mean=0.0, std=0.05)
        model.eval()

        x = torch.rand(1, 3, 64, 64)
        box = torch.tensor([[10.0, 12.0, 50.0, 52.0]])
        with torch.no_grad():
            y_unmerged = model(x, box)
            model.merge_lora_for_inference()
            y_merged = model(x, box)
            model.unmerge_lora()
            y_restored = model(x, box)

        torch.testing.assert_close(y_unmerged, y_merged, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(y_unmerged, y_restored, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
