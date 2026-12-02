"""Kiểm thử pipeline MedSAM-LoRA trên BraTS2020 & đối sánh Tuần 2 vs Tuần 4 (Lâm Gia Bảo)."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from engine.train_medsam_lora_bao import (
    compare_week2_vs_week4,
    extract_case_id,
    fast_exact_hd95,
    forward_sam_boxes,
    load_per_sample_csv,
    preprocess_minmax_batch,
    save_per_sample_csv,
)
from models.medsam_lora import MedSamLoRA
from utils.metrics import hd95


class _MiniPatchEmbed(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=4, stride=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).permute(0, 2, 3, 1)  # (B, H/4, W/4, dim) giống SAM ImageEncoderViT


class _MiniAttn(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return self.proj(q + k + v)


class _MiniBlock(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.attn = _MiniAttn(dim)
        self.mlp = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.attn(x))


class _MiniImageEncoder(nn.Module):
    def __init__(self, dim: int = 32, depth: int = 4, out_ch: int = 16, grid: int = 16):
        super().__init__()
        self.patch_embed = _MiniPatchEmbed(dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, grid, grid, dim))
        self.blocks = nn.ModuleList([_MiniBlock(dim) for _ in range(depth)])
        self.neck = nn.Conv2d(dim, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch_embed(x) + self.pos_embed
        for blk in self.blocks:
            h = blk(h)
        return self.neck(h.permute(0, 3, 1, 2))


class _MiniPromptEncoder(nn.Module):
    def __init__(self, out_ch: int = 16, grid: int = 16):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(1, out_ch, grid, grid))
        self.box_proj = nn.Linear(4, out_ch)

    def get_dense_pe(self) -> torch.Tensor:
        return self.pe

    def forward(self, points=None, boxes=None, masks=None):
        bs = boxes.shape[0]
        sparse = self.box_proj(boxes)
        dense = torch.zeros(bs, self.pe.shape[1], self.pe.shape[2], self.pe.shape[3], device=boxes.device)
        return sparse, dense


class _MiniMaskDecoder(nn.Module):
    def __init__(self, in_ch: int = 16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, 1, kernel_size=1),
        )

    def forward(self, image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings, multimask_output=False):
        if image_embeddings.shape[0] != 1:
            raise RuntimeError("MaskDecoder yêu cầu batch=1 mỗi lần gọi")
        feat = image_embeddings + dense_prompt_embeddings + sparse_prompt_embeddings.mean(dim=1)[:, :, None, None]
        return self.conv(feat), torch.ones(1, 1, device=feat.device)


class _MiniSAM(nn.Module):
    def __init__(self, dim: int = 32, depth: int = 4, out_ch: int = 16, grid: int = 16):
        super().__init__()
        self.image_encoder = _MiniImageEncoder(dim=dim, depth=depth, out_ch=out_ch, grid=grid)
        self.prompt_encoder = _MiniPromptEncoder(out_ch=out_ch, grid=grid)
        self.mask_decoder = _MiniMaskDecoder(in_ch=out_ch)


class TestBaoWeek4Pipeline(unittest.TestCase):
    def test_extract_case_id_supports_both_brats_formats(self):
        self.assertEqual(
            extract_case_id({"case_id": "BraTS20_Training_012", "img_path": "a/b.png"}),
            "BraTS20_Training_012",
        )
        self.assertEqual(
            extract_case_id({"volume": 100, "img_path": "dataset/brats2020_png/images/volume_100_slice_055.png"}),
            "volume_100",
        )
        self.assertEqual(
            extract_case_id({"img_path": "dataset/brats2020_png/images/BraTS20_Training_045_z072.png"}),
            "BraTS20_Training_045",
        )
        self.assertEqual(
            extract_case_id({"img_path": "dataset/brats2020_png/images/volume_88_slice_040.png"}),
            "volume_88",
        )

    def test_fast_exact_hd95_matches_full_hd95_bit_for_bit(self):
        rng = np.random.RandomState(7)
        gt = np.zeros((256, 256), dtype=bool)
        pred = np.zeros((256, 256), dtype=bool)
        gt[60:110, 80:140] = True
        pred[65:118, 76:135] = True
        self.assertAlmostEqual(fast_exact_hd95(pred, gt), hd95(pred, gt), places=12)

        gt_border = np.zeros((128, 128), dtype=bool)
        pred_border = np.zeros((128, 128), dtype=bool)
        gt_border[0:20, 0:25] = True
        pred_border[0:24, 0:18] = True
        self.assertAlmostEqual(fast_exact_hd95(pred_border, gt_border), hd95(pred_border, gt_border), places=12)

        empty = np.zeros((64, 64), dtype=bool)
        self.assertEqual(fast_exact_hd95(empty, empty), 0.0)
        self.assertTrue(np.isnan(fast_exact_hd95(empty, pred_border[:64, :64])))
        rand_mask = rng.rand(96, 96) > 0.85
        self.assertAlmostEqual(fast_exact_hd95(rand_mask, rand_mask), 0.0, places=12)

    def test_preprocess_minmax_and_unified_forward_with_grad_checkpoint(self):
        torch.manual_seed(0)
        base_sam = _MiniSAM(dim=32, depth=4, out_ch=16, grid=16)
        lora_model = MedSamLoRA(base_sam, lora_r=4, lora_alpha=8.0, lora_dropout=0.0)

        imgs = torch.rand(2, 3, 64, 64) * 5.0 + 2.0
        normed = preprocess_minmax_batch(imgs)
        self.assertAlmostEqual(float(normed[0].min()), 0.0, places=5)
        self.assertAlmostEqual(float(normed[0].max()), 1.0, places=5)

        boxes = torch.tensor([[8.0, 10.0, 48.0, 52.0], [12.0, 12.0, 56.0, 58.0]])
        lora_model.eval()
        logits_eval = forward_sam_boxes(lora_model.sam, imgs, boxes, grad_checkpoint=False, training_mode=False)
        self.assertEqual(tuple(logits_eval.shape), (2, 1, 64, 64))

        lora_model.train()
        logits_gc = forward_sam_boxes(lora_model.sam, imgs, boxes, grad_checkpoint=True, training_mode=True)
        logits_gc.mean().backward()
        lora_grads = [p.grad for p in lora_model.lora_parameters()]
        self.assertTrue(any(g is not None and g.abs().sum().item() > 0 for g in lora_grads))

    def test_compare_week2_vs_week4_patient_level_aggregation_and_cache_roundtrip(self):
        zs_rows = []
        lora_rows = []
        sid = 0
        for case_i in range(8):
            cid = f"BraTS20_Training_{case_i + 1:03d}"
            for sl in range(3):
                zs_rows.append(
                    {
                        "sample_idx": sid,
                        "case_id": cid,
                        "slice": sl,
                        "img_path": f"{cid}_z{sl:03d}.png",
                        "dice": 0.78 + 0.005 * case_i,
                        "iou": 0.67 + 0.004 * case_i,
                        "hd95": 24.0 - 0.5 * case_i,
                        "pred_empty": 0,
                        "gt_empty": 0,
                    }
                )
                lora_rows.append(
                    {
                        "sample_idx": sid,
                        "case_id": cid,
                        "slice": sl,
                        "img_path": f"{cid}_z{sl:03d}.png",
                        "dice": 0.85 + 0.005 * case_i,
                        "iou": 0.76 + 0.004 * case_i,
                        "hd95": 15.0 - 0.5 * case_i,
                        "pred_empty": 0,
                        "gt_empty": 0,
                    }
                )
                sid += 1

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cache_p = out_dir / "zs_cache.csv"
            save_per_sample_csv(zs_rows, cache_p)
            reloaded = load_per_sample_csv(cache_p)
            self.assertEqual(len(reloaded), len(zs_rows))
            self.assertEqual(reloaded[0]["case_id"], "BraTS20_Training_001")

            comp = compare_week2_vs_week4(reloaded, lora_rows, out_dir, n_boot=500, seed=42)
            self.assertEqual(comp["n_cases"], 8)
            self.assertEqual(comp["n_slices"], 24)
            self.assertEqual(comp["case_level"]["dice"]["n_valid"], 8)
            self.assertEqual(comp["slice_level"]["dice"]["n_valid"], 24)
            self.assertAlmostEqual(comp["case_level"]["dice"]["delta_mean"], 0.07, places=6)
            self.assertAlmostEqual(comp["case_level"]["hd95"]["delta_mean"], -9.0, places=6)
            self.assertEqual(comp["case_level"]["dice"]["win_rate"], 1.0)
            self.assertEqual(comp["case_level"]["hd95"]["win_rate"], 1.0)

            for fname in (
                "per_image_comparison.csv",
                "per_case_comparison.csv",
                "comparison_week2_vs_week4.csv",
                "comparison_week2_vs_week4.json",
                "week4_dice_hd95_comparison.png",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Thiếu file {fname}")

            with open(out_dir / "per_case_comparison.csv", encoding="utf-8") as f:
                case_table = list(csv.DictReader(f))
            self.assertEqual(len(case_table), 8)
            summary_json = json.loads((out_dir / "comparison_week2_vs_week4.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_json["primary_inference_level"], "case_level")


if __name__ == "__main__":
    unittest.main()
