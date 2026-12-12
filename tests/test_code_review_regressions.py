"""Regression unit tests covering code-review Blocking & Important fixes (B1-B15, I1-I16)."""
from __future__ import annotations

import ast
import concurrent.futures
import csv
import json
import re
import tempfile
import unittest
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from segment_anything.modeling import (
    ImageEncoderViT,
    MaskDecoder,
    PromptEncoder,
    Sam,
    TwoWayTransformer,
)
from transformers import ViTConfig, ViTModel

from data.build_dataset import detect_h5_brain_mask
from data.unified_dataset import UnifiedBrainMRIDataset
from models.auto_prompt import AutoPromptGenerator, compute_layercam, fuse_rollout_and_layercam
from models.cascaded_pipeline import BrainTumorCascadedPipeline, ImageEmbeddingCache
from models.medsam_lora import MedSamLoRA
from models.vit_lora import ViTDetBoxHead, ViTLoRA
from utils.losses import FocalLossWithLabelSmoothing, WeightedLabelSmoothingCrossEntropy
from utils.metrics import dice_score, optimize_detection_threshold, pointing_game_hit
from utils.postprocess import PostProcessConfig, map_mask_to_original, morphological_postprocess
from utils.symmetry_filter import apply_bilateral_symmetry_filter, compute_mri_quality_metrics


def _make_tiny_vit(hidden_size: int = 32, num_layers: int = 2, image_size: int = 224, patch_size: int = 16) -> ViTModel:
    cfg = ViTConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        intermediate_size=hidden_size * 2,
        image_size=image_size,
        patch_size=patch_size,
    )
    cfg._attn_implementation = "eager"
    return ViTModel(cfg, add_pooling_layer=False)


def _make_tiny_medsam() -> MedSamLoRA:
    sam = Sam(
        image_encoder=ImageEncoderViT(
            img_size=32,
            patch_size=8,
            embed_dim=32,
            depth=2,
            num_heads=4,
            out_chans=32,
            use_rel_pos=True,
            window_size=2,
            global_attn_indexes=(1,),
        ),
        prompt_encoder=PromptEncoder(
            embed_dim=32,
            image_embedding_size=(4, 4),
            input_image_size=(32, 32),
            mask_in_chans=8,
        ),
        mask_decoder=MaskDecoder(
            transformer_dim=32,
            transformer=TwoWayTransformer(depth=2, embedding_dim=32, num_heads=4, mlp_dim=64),
            num_multimask_outputs=3,
            iou_head_depth=3,
            iou_head_hidden_dim=32,
        ),
    )
    return MedSamLoRA(sam, lora_r=4, lora_alpha=8.0)


class TestFocalLossCalibrationB5(unittest.TestCase):
    def test_focal_gamma_zero_matches_weighted_ce_and_uses_true_class_pt(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(12, 4, dtype=torch.float32)
        targets = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
        weights = torch.tensor([0.5, 1.5, 1.0, 2.0], dtype=torch.float32)

        # When gamma=0 and unweighted, FocalLossWithLabelSmoothing must equal label-smoothed CE
        focal_g0 = FocalLossWithLabelSmoothing(gamma=0.0, label_smoothing=0.05)
        wce = WeightedLabelSmoothingCrossEntropy(label_smoothing=0.05)
        self.assertTrue(torch.allclose(focal_g0(logits, targets), wce(logits, targets), atol=1e-6))

        # Per-sample class weights scale by true target class w[tgt]
        focal_none_unw = FocalLossWithLabelSmoothing(gamma=2.0, label_smoothing=0.05, reduction="none")(logits, targets)
        focal_none_w = FocalLossWithLabelSmoothing(
            class_weights=weights, gamma=2.0, label_smoothing=0.05, reduction="none"
        )(logits, targets)
        self.assertTrue(torch.allclose(focal_none_w, focal_none_unw * weights[targets], atol=1e-6))

        # True-class p_t modulation: higher confidence on true class must strictly reduce loss
        focal_g2 = FocalLossWithLabelSmoothing(gamma=2.0, label_smoothing=0.1)
        confident = torch.tensor([[6.0, -2.0, -2.0, -2.0]])
        uncertain = torch.tensor([[0.1, 0.0, 0.0, 0.0]])
        t = torch.tensor([0])
        self.assertLess(float(focal_g2(confident, t)), float(focal_g2(uncertain, t)))
        # Even with label smoothing, focal loss at very high true-class p_t -> ~0 because (1 - p_t)^2 -> 0
        self.assertLess(float(focal_g2(confident, t)), 1e-3)


class TestMedSamLoRAStateSafetyB6B15(unittest.TestCase):
    def test_auto_unmerge_on_train_and_load_checkpoint_and_strict_missing_keys(self) -> None:
        torch.manual_seed(42)
        model = _make_tiny_medsam()
        # Non-zero lora_B so merge actually mutates qkv weights
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.data.fill_(0.05)

        x = torch.randn(1, 3, 32, 32)
        box = torch.tensor([[4.0, 4.0, 24.0, 24.0]])
        model.eval()
        with torch.no_grad():
            out_unmerged = model(x, box)

        def _is_merged(m: MedSamLoRA) -> bool:
            return any(getattr(mod, "merged", False) for mod in m.sam.image_encoder.modules())

        model.merge_lora_for_inference()
        self.assertTrue(_is_merged(model))
        with torch.no_grad():
            out_merged = model(x, box)
        self.assertTrue(torch.allclose(out_unmerged, out_merged, atol=1e-5))

        # Calling train(True) must automatically unmerge so LoRA gradients don't double-count
        model.train(True)
        self.assertFalse(_is_merged(model))
        model.eval()
        with torch.no_grad():
            out_after_train = model(x, box)
        self.assertTrue(torch.allclose(out_unmerged, out_after_train, atol=1e-5))

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "medsam_lora.pt"
            model.save_checkpoint(ckpt)

            # Re-merge then load_checkpoint must auto-unmerge cleanly
            model.merge_lora_for_inference()
            self.assertTrue(_is_merged(model))
            model.load_checkpoint(ckpt)
            self.assertFalse(_is_merged(model))

            # Truncated trainable state_dict must fail strict load
            bad_ckpt = Path(tmp) / "bad.pt"
            raw = torch.load(ckpt, map_location="cpu", weights_only=False)
            first_key = next(iter(raw["state_dict"].keys()))
            del raw["state_dict"][first_key]
            torch.save(raw, bad_ckpt)
            with self.assertRaises(RuntimeError):
                model.load_checkpoint(bad_ckpt)


class TestAutoPromptAndBoxHeadB3B7B8I7(unittest.TestCase):
    def test_dynamic_grid_side_non_14x14(self) -> None:
        torch.manual_seed(1)
        backbone = _make_tiny_vit(hidden_size=32, num_layers=2, image_size=192, patch_size=16)
        model = ViTLoRA(
            num_classes=2,
            lora_r=4,
            lora_alpha=8,
            use_box_head=True,
            sfp_dim=16,
            pretrained=False,
            backbone=backbone,
        )
        x = torch.randn(1, 3, 192, 192)
        cam = compute_layercam(model, x)
        # 192 / 16 = 12 -> grid must be (1, 12, 12), NOT hardcoded 14x14
        self.assertEqual(cam["layercam_grid"].shape, (1, 12, 12))

        gen = AutoPromptGenerator(model, mode="auto", out_size=(256, 256))
        out = gen.generate(x)
        self.assertEqual(out["boxes_1024"].shape, (1, 4))
        self.assertEqual(out["point_coords_1024"].shape, (1, 2, 2))

    def test_saliency_opt_in_neg_point_outside_final_box_and_inference_mode_grad_safety(self) -> None:
        torch.manual_seed(3)
        backbone = _make_tiny_vit(hidden_size=32, num_layers=2, image_size=224, patch_size=16)
        model = ViTLoRA(
            num_classes=4,
            lora_r=4,
            lora_alpha=8,
            use_box_head=True,
            sfp_dim=16,
            pretrained=False,
            backbone=backbone,
        )
        x = torch.randn(2, 3, 224, 224)

        # Verify default saliency_weight=0.0 preserves layercam_map vs opt-in saliency_weight=0.25
        rollout_g = torch.rand(2, 14, 14)
        cam_g = torch.rand(2, 14, 14)
        pmask = torch.ones(2, 64, 64)
        f_pure = fuse_rollout_and_layercam(
            rollout_g, cam_g, parenchyma_mask=pmask, out_size=(64, 64), images_224=x, saliency_weight=0.0
        )
        f_blend = fuse_rollout_and_layercam(
            rollout_g, cam_g, parenchyma_mask=pmask, out_size=(64, 64), images_224=x, saliency_weight=0.25
        )
        self.assertFalse(torch.allclose(f_pure["fused_heatmap"], f_blend["fused_heatmap"], atol=1e-4))
        self.assertTrue(torch.allclose(f_pure["layercam_map"], f_blend["layercam_map"], atol=1e-6))

        # Preserve existing .grad on model parameters AND work inside torch.inference_mode()
        sentinel = torch.full_like(model.head.weight, 7.25)
        model.head.weight.grad = sentinel.clone()

        gen = AutoPromptGenerator(model, mode="box_head", out_size=(1024, 1024))
        with torch.inference_mode():
            out = gen.generate(x)

        self.assertTrue(torch.equal(model.head.weight.grad, sentinel))

        # Negative point (index 1) must lie strictly outside final_boxes_1024
        boxes = out["boxes_1024"]
        neg_pts = out["point_coords_1024"][:, 1, :]
        for i in range(boxes.shape[0]):
            x0, y0, x1, y1 = boxes[i]
            nx, ny = neg_pts[i]
            inside = (nx > x0 + 1e-3) and (nx < x1 - 1e-3) and (ny > y0 + 1e-3) and (ny < y1 - 1e-3)
            self.assertFalse(inside, f"Negative point {(nx, ny)} fell inside final box {boxes[i]}")

    def test_vitdet_box_head_spatial_heatmap_is_shift_invariant(self) -> None:
        torch.manual_seed(0)
        head = ViTDetBoxHead(hidden_size=32, sfp_dim=16, dropout=0.0).eval()
        tokens = torch.randn(2, 196, 32)
        hm1 = head.spatial_heatmap(tokens)
        hm2 = head.spatial_heatmap(tokens + 10.0)
        self.assertEqual(hm1.shape, (2, 28, 28))
        self.assertTrue(torch.allclose(hm1, hm2, atol=1e-5))


class TestCacheAndPreprocessI6(unittest.TestCase):
    def test_embedding_cache_thread_safety_device_norm_and_clone_isolation(self) -> None:
        cache = ImageEmbeddingCache(max_size=8)
        t = torch.ones((1, 4, 4), dtype=torch.float32)
        cache.put("k1", t)
        # Querying with torch.device("cpu") or "cpu" must hit
        hit = cache.get("k1", torch.device("cpu"))
        self.assertIsNotNone(hit)
        # Mutating returned tensor must NOT corrupt cached value
        hit.fill_(99.0)
        hit2 = cache.get("k1", "cpu")
        self.assertTrue(torch.all(hit2 == 1.0))

        # Concurrent puts & gets across 8 threads must not raise or corrupt state
        def worker(tid: int) -> int:
            hits = 0
            for j in range(30):
                key = f"k_{(tid + j) % 10}"
                cache.put(key, torch.full((1, 2, 2), float(tid)))
                if cache.get(key, torch.device("cpu")) is not None:
                    hits += 1
            return hits

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(worker, range(8)))
        self.assertTrue(all(r > 0 for r in results))
        self.assertLessEqual(len(cache), 8)

    def test_pipeline_preprocess_handles_uint16_and_float64(self) -> None:
        pipe = BrainTumorCascadedPipeline.__new__(BrainTumorCascadedPipeline)
        from models.cascaded_pipeline import PipelineConfig
        pipe.config = PipelineConfig(use_skull_crop=False, use_clahe=False)

        img_u16 = np.linspace(0, 4095, 64 * 64, dtype=np.uint16).reshape(64, 64)
        rgb_u16, _, _ = pipe.preprocess_image(img_u16)
        self.assertEqual(rgb_u16.dtype, np.uint8)
        self.assertEqual(rgb_u16.shape, (64, 64, 3))
        self.assertEqual(int(rgb_u16.max()), 255)

        img_f64 = np.linspace(-2.0, 3.0, 64 * 64, dtype=np.float64).reshape(64, 64)
        rgb_f64, _, _ = pipe.preprocess_image(img_f64)
        self.assertEqual(rgb_f64.dtype, np.uint8)
        self.assertEqual(rgb_f64.shape, (64, 64, 3))
        self.assertEqual(int(rgb_f64.min()), 0)
        self.assertEqual(int(rgb_f64.max()), 255)


class TestDataAndUtilsB11B12I8I9I10(unittest.TestCase):
    def test_detect_h5_brain_mask_handles_negative_background(self) -> None:
        vol = np.full((32, 32, 3), -1.5, dtype=np.float32)
        vol[8:24, 8:24, :] = -0.2  # negative intensity inside brain, distinct from background -1.5
        vol[12:18, 12:18, :] = 1.8
        mask = detect_h5_brain_mask(vol)
        self.assertEqual(mask.shape, (32, 32, 3))
        self.assertTrue(mask[10, 10, 0])
        self.assertTrue(mask[15, 15, 0])
        self.assertFalse(mask[0, 0, 0])
        self.assertFalse(mask[31, 31, 2])

    def test_unified_dataset_dirty_mask_rotation_tight_box_and_return_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = np.zeros((128, 128, 3), dtype=np.uint8)
            img[16:112, 16:112] = 100
            # Dirty JPEG-like mask: noise=3 outside, foreground=252 inside a diagonal bar
            mask = np.full((128, 128), 3, dtype=np.uint8)
            cv2.rectangle(mask, (40, 40), (88, 60), 252, thickness=-1)
            cv2.imwrite(str(root / "img.png"), img)
            cv2.imwrite(str(root / "mask.png"), mask)

            ann = root / "ann.json"
            ann.write_text(json.dumps([{
                "dataset": "brisc2025",
                "split": "train",
                "img_path": "img.png",
                "mask_path": "mask.png",
                "has_mask": True,
                "has_tumor": 1,
                "sub_class_label": 1,
                "gt_box": [40, 40, 89, 61],
            }]), encoding="utf-8")

            # Dirty mask binarization (noise 3 -> 0, foreground 252 -> 1) + return_224=False
            ds_eval = UnifiedBrainMRIDataset(
                [str(ann)], root=root, train=False, return_224=False, return_1024=True
            )
            s = ds_eval[0]
            self.assertNotIn("image_224", s)
            self.assertIn("image_1024", s)
            # Only the rectangle (~49*21 out of 128*128 ~ 6%) should be foreground, NOT 100%
            fg_ratio = float(s["gt_mask"].float().mean())
            self.assertGreater(fg_ratio, 0.03)
            self.assertLess(fg_ratio, 0.12)

            # Deterministic 45-degree rotation: tight box must match rotated mask tightly
            rot_aug = A.Compose(
                [A.Rotate(limit=(45, 45), p=1.0, border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0)],
                bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"], min_visibility=0.05),
            )
            ds_rot = UnifiedBrainMRIDataset(
                [str(ann)], root=root, train=True, transform=rot_aug, return_1024=False
            )
            sr = ds_rot[0]
            self.assertIn("image_224", sr)
            self.assertNotIn("image_1024", sr)
            self.assertTrue(bool(sr["has_box"].item()))
            box = sr["gt_box"].numpy()
            self.assertTrue(np.all(np.isfinite(box)))
            self.assertGreater(box[2], box[0])
            self.assertGreater(box[3], box[1])

    def test_postprocess_prompt_box_priority_and_out_of_bounds_crop_box(self) -> None:
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[10:25, 10:25] = 1   # larger off-box artifact (225 px)
        mask[60:64, 60:64] = 1   # tiny true tumor (16 px) inside prompt_box
        out = morphological_postprocess(
            mask,
            config=PostProcessConfig(opening_kernel=5, closing_kernel=3, min_area_px=32, keep_largest_only=True),
            prompt_box=(55, 55, 70, 70),
        )
        # Tiny tumor inside prompt_box must be preserved (opening guard) and beat off-box artifact
        self.assertTrue(out[61, 61])
        self.assertFalse(out[15, 15])

        # Out-of-bounds crop_box must clip safely instead of crashing
        crop_mask = np.ones((20, 20), dtype=np.uint8)
        mapped = map_mask_to_original(crop_mask, crop_box=(-10, -5, 120, 110), orig_shape=(64, 64))
        self.assertEqual(mapped.shape, (64, 64))
        self.assertTrue(mapped.all())

    def test_metrics_nan_safety_shape_check_and_pointing_game_bounds(self) -> None:
        with self.assertRaises(ValueError):
            dice_score(np.zeros((10, 10)), np.zeros((10, 12)))

        gt_mask = np.ones((10, 10), dtype=np.uint8)
        self.assertFalse(pointing_game_hit((-1.0, 5.0), gt_mask=gt_mask))
        self.assertFalse(pointing_game_hit((10.0, 5.0), gt_mask=gt_mask))
        self.assertTrue(pointing_game_hit((5.0, 5.0), gt_mask=gt_mask))

        # NaN probability should be rejected or filtered cleanly without silent NaN corruption
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, float("nan"), 0.8, 0.9])
        opt = optimize_detection_threshold(y_true, y_prob, target_recall=0.95)
        self.assertTrue(np.isfinite(opt["best"]["threshold"]))
        self.assertTrue(np.isfinite(opt["best"]["recall"]))


class TestSymmetryFilterAndCrossMemberConsistency(unittest.TestCase):
    def test_symmetry_filter_handles_nan_and_mismatched_saliency_shape(self) -> None:
        img = np.zeros((160, 160), dtype=np.float32)
        cv2.ellipse(img, (80, 80), (55, 65), 0, 0, 360, 0.5, -1)
        img[10, 10] = float("nan")
        img[11, 11] = float("inf")
        qm = compute_mri_quality_metrics(img)
        self.assertTrue(np.isfinite(qm.laplacian_var))
        self.assertTrue(np.isfinite(qm.blur_motion_score))

        # Saliency map at different spatial shape (64x64) than image (160x160)
        sal = np.zeros((64, 64), dtype=np.float32)
        cv2.circle(sal, (42, 30), 6, 1.0, -1)
        sal[0, 0] = float("nan")
        filtered, asym, diag = apply_bilateral_symmetry_filter(img, sal)
        self.assertEqual(filtered.shape, (64, 64))
        self.assertEqual(asym.shape, (64, 64))
        self.assertTrue(np.all(np.isfinite(filtered)))
        self.assertTrue(np.isfinite(diag.peak_suppression_ratio))

        with self.assertRaises(ValueError):
            apply_bilateral_symmetry_filter(img, np.zeros((0, 0), dtype=np.float32))

    def test_week6_cross_member_tables_are_100_percent_synchronized(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        with (repo / "reports/tuan6/master_3methods_baseline_table.csv").open("r", encoding="utf-8-sig") as fh:
            q_rows = list(csv.DictReader(fh))
        with (repo / "reports/tuan6/bao/table1_3methods_overall_4datasets.csv").open("r", encoding="utf-8-sig") as fh:
            b_rows = list(csv.DictReader(fh))
        hai_sum = json.loads((repo / "reports/tuan6/hai/week6_failure_summary.json").read_text(encoding="utf-8-sig"))
        huy_sum = json.loads((repo / "reports/tuan6/huy_scenario_a/results/summary.json").read_text(encoding="utf-8-sig"))

        # Quyet vs Bao must agree on DS2 Oracle, DS2 MedSAM Oracle HD95, DS3 Oracle, DS4 Oracle & E2E
        q_ds2_ora = next(r for r in q_rows if r["dataset"] == "DS2: indk214" and r["method"].startswith("3a."))
        b_ds2_ora = next(r for r in b_rows if r["dataset"] == "DS2: indk214" and r["method_group"] == "3a. ViTSAM + LoRA (Oracle)")
        self.assertEqual(float(q_ds2_ora["mask_dice_pct"]), float(b_ds2_ora["mask_dice_pct"]))
        self.assertEqual(float(q_ds2_ora["mask_iou_pct"]), float(b_ds2_ora["mask_iou_pct"]))
        self.assertEqual(float(q_ds2_ora["hd95_px"]), float(b_ds2_ora["hd95_px"]))

        q_ds2_med = next(r for r in q_rows if r["dataset"] == "DS2: indk214" and r["method"].startswith("2."))
        b_ds2_med = next(r for r in b_rows if r["dataset"] == "DS2: indk214" and r["method_group"] == "2. MedSAM" and "Oracle" in r["variant"])
        self.assertEqual(float(q_ds2_med["hd95_px"]), float(b_ds2_med["hd95_px"]))

        q_ds4_e2e = next(r for r in q_rows if r["dataset"] == "DS4: BraTS2020" and r["method"].startswith("3b."))
        b_ds4_e2e = next(r for r in b_rows if r["dataset"] == "DS4: BraTS2020" and r["method_group"] == "3b. ViTSAM + LoRA (E2E TP)")
        self.assertEqual(float(q_ds4_e2e["mask_dice_pct"]), float(b_ds4_e2e["mask_dice_pct"]))
        self.assertEqual(float(q_ds4_e2e["hd95_px"]), float(b_ds4_e2e["hd95_px"]))

        # Hai Colab real-MRI audit preserved after offline run
        self.assertEqual(hai_sum["total_samples_audited"], 8689)
        self.assertEqual(hai_sum["real_mri_colab_audit"]["n_real_quality_checked"], 295)
        self.assertEqual(hai_sum["real_mri_colab_audit"]["n_real_symmetry_checked"], 113)
        self.assertTrue(hai_sum["real_mri_colab_audit"]["has_fig4_real_grid"])

        # Huy Scenario A published metrics intact
        self.assertEqual(huy_sum["n_samples"], 253)
        self.assertAlmostEqual(huy_sum["binary_roc_auc"], 0.905267, places=4)
        self.assertAlmostEqual(huy_sum["pr_auc_ap"], 0.941815, places=4)


class TestNotebooksCIHygiene(unittest.TestCase):
    def test_all_notebooks_clean_valid_ast_and_branch_refs(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        nbs = sorted((repo / "notebooks").glob("*.ipynb"))
        self.assertGreaterEqual(len(nbs), 12)
        branch_re = re.compile(r"""^\s*(?:BRANCH|REPO_BRANCH|REPO_REF)\s*=\s*['"]([^'"]+)['"]""")

        for nb_path in nbs:
            nb = json.loads(nb_path.read_text(encoding="utf-8-sig"))
            for idx, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                self.assertEqual(cell.get("outputs", []), [], f"Dirty output in {nb_path.name} cell {idx}")
                src = "".join(cell.get("source", []))
                clean_lines = []
                for line in src.splitlines():
                    m = branch_re.match(line)
                    if m:
                        self.assertIn(m.group(1), {"dev", "main"}, f"Bad branch ref in {nb_path.name}: {line}")
                    if line.lstrip().startswith(("!", "%")):
                        indent = line[: len(line) - len(line.lstrip())]
                        clean_lines.append(indent + "pass")
                    else:
                        clean_lines.append(line)
                ast.parse("\n".join(clean_lines), filename=f"{nb_path.name}:cell_{idx}")


if __name__ == "__main__":
    unittest.main()
