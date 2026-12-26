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


class TestCleanArchitectureBoundaries(unittest.TestCase):
    """Kiểm chứng chống hồi quy cho các giao diện đóng gói lõi (UnifiedDataset, Pipeline, Result, Meter)."""

    def test_unified_dataset_record_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = np.full((32, 32, 3), 120, dtype=np.uint8)
            cv2.imwrite(str(root / "a.png"), img)
            ann = root / "ann.json"
            recs = [
                {
                    "dataset": "brisc2025",
                    "split": "test",
                    "img_path": "a.png",
                    "mask_path": None,
                    "has_mask": False,
                    "has_tumor": i % 2,
                    "sub_class_label": i % 2,
                    "gt_box": None,
                }
                for i in range(10)
            ]
            ann.write_text(json.dumps(recs), encoding="utf-8")
            ds = UnifiedBrainMRIDataset(str(ann), root=str(root), train=False, return_1024=False)
            self.assertEqual(len(ds.iter_records()), 10)
            self.assertEqual(ds.get_record(1)["has_tumor"], 1)

            remaining = ds.filter_records(lambda r: int(r["has_tumor"]) == 1)
            self.assertEqual(remaining, 5)
            self.assertEqual(len(ds), 5)

            kept = ds.subsample(limit=3, seed=42)
            self.assertEqual(kept, 3)
            self.assertEqual(len(ds), 3)

            replaced = ds.replace_records(recs[:2])
            self.assertEqual(replaced, 2)
            self.assertEqual(len(ds), 2)

    def test_pipeline_runtime_options_cache_resize_and_pure_fp16_restore(self) -> None:
        from models.cascaded_pipeline import PipelineConfig, PipelineResult
        from transformers import ViTConfig

        tiny_cfg = ViTConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            image_size=224,
            patch_size=16,
        )
        vit = ViTLoRA(num_classes=2, lora_r=4, lora_alpha=8, use_box_head=False, pretrained=False, vit_config=tiny_cfg)

        class _TinyMedSam(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = torch.nn.Linear(4, 4)
                self.merged = False

            def param_counts(self) -> dict:
                tot = sum(p.numel() for p in self.parameters())
                return {"total": tot, "trainable": tot, "lora_params": 0}

            def merge_lora_for_inference(self) -> None:
                self.merged = True

            def unmerge_lora(self) -> None:
                self.merged = False

        pipe = BrainTumorCascadedPipeline(
            vit_model=vit,
            medsam_model=_TinyMedSam(),  # type: ignore[arg-type]
            config=PipelineConfig(use_skull_crop=True, use_clahe=True, detection_threshold=0.35, cache_max_size=4),
            device="cpu",
        )
        self.assertAlmostEqual(pipe.detection_threshold, 0.35)
        prof = pipe.param_profile()
        self.assertIn("vit", prof)
        self.assertIn("medsam", prof)
        self.assertFalse(pipe.is_lora_merged())
        pipe.set_lora_merged(True)
        self.assertTrue(pipe.is_lora_merged())
        pipe.set_lora_merged(False)
        self.assertFalse(pipe.is_lora_merged())

        # Cache set_max_size trims excess LRU entries safely
        cache = ImageEmbeddingCache(max_size=4)
        for i in range(4):
            cache.put(f"k{i}", torch.ones((1, 2, 2)))
        self.assertEqual(cache.set_max_size(2), 2)
        self.assertEqual(len(cache), 2)
        self.assertIsNone(cache.get("k0", "cpu"))
        self.assertIsNotNone(cache.get("k3", "cpu"))

        # runtime_options restores all fields even if an error is raised inside the block
        with self.assertRaises(RuntimeError):
            with pipe.runtime_options(
                use_skull_crop=False,
                use_clahe=False,
                detection_threshold=0.80,
                cache_max_size=2,
                clear_cache_on_enter=True,
            ):
                self.assertAlmostEqual(pipe.detection_threshold, 0.80)
                self.assertEqual(pipe.cache_stats()["max_size"], 2)
                raise RuntimeError("boom")
        self.assertAlmostEqual(pipe.detection_threshold, 0.35)
        self.assertEqual(pipe.cache_stats()["max_size"], 4)

        # pure_fp16_mode converts to half and restores exact FP32 weights on exit
        orig_w = vit.head.weight.detach().clone()
        with pipe.pure_fp16_mode():
            self.assertEqual(vit.head.weight.dtype, torch.float16)
        self.assertEqual(vit.head.weight.dtype, torch.float32)
        self.assertTrue(torch.equal(vit.head.weight.detach(), orig_w))

        # PipelineResult query helpers
        raw = np.zeros((8, 8), dtype=bool)
        raw[1:3, 1:3] = True
        fin = np.zeros((8, 8), dtype=bool)
        fin[1:2, 1:3] = True
        pr = PipelineResult(
            has_tumor=True,
            early_exit=False,
            tumor_prob=0.9,
            pred_class=1,
            pred_label="Tumor",
            class_probs=[0.1, 0.9],
            orig_shape=(8, 8),
            crop_box=(0, 0, 8, 8),
            crop_fallback=False,
            prompt_mode_used="box",
            box_1024=None,
            box_orig=None,
            point_coords_1024=None,
            point_coords_orig=np.array([[3.5, 4.5], [0.5, 0.5]], dtype=np.float32),
            point_labels=np.array([1, 0], dtype=np.int64),
            raw_mask_orig=raw,
            final_mask_orig=fin,
            timings_ms={"total": 12.5, "stage1": 4.0},
        )
        self.assertEqual(pr.raw_mask_pixels(), 4)
        self.assertEqual(pr.final_mask_pixels(), 2)
        self.assertTrue(pr.has_raw_mask())
        self.assertTrue(pr.has_final_mask())
        self.assertAlmostEqual(pr.timing_ms("total"), 12.5)
        self.assertAlmostEqual(pr.timing_ms("missing", default=1.0), 1.0)
        self.assertEqual(pr.timing_breakdown()["stage1"], 4.0)
        self.assertEqual(pr.primary_point_orig(), (3.5, 4.5))

    def test_inference_result_and_segmentation_meter_helpers(self) -> None:
        from app.inference_service import InferenceResult
        from app.tumor_area import compute_tumor_area
        from utils.metrics import SegmentationMeter

        dummy = np.zeros((4, 4, 3), dtype=np.uint8)
        empty_mask = np.zeros((4, 4), dtype=bool)
        ir = InferenceResult(
            original_rgb=dummy,
            overlay_rgb=dummy,
            mask_orig=empty_mask,
            has_tumor=False,
            early_exit=True,
            tumor_prob=0.05,
            pred_class=0,
            pred_label="No Tumor",
            class_probs={"No Tumor": 0.95, "Tumor": 0.05},
            class_probs_list=[0.95, 0.05],
            area=compute_tumor_area(empty_mask, pixel_spacing_mm=None),
            orig_shape=(4, 4),
            crop_box=(0, 0, 4, 4),
            crop_fallback=False,
            prompt_mode_used=None,
            box_orig=None,
            point_coords_orig=None,
            point_labels=None,
            cache_hit=False,
            fp16_active=False,
            latency_ms=5.0,
            timings_ms={"total": 5.0},
            status_message="ok",
            warnings=["w_end"],
        )
        ir.prepend_warnings(["w_start"])
        self.assertEqual(ir.warnings, ["w_start", "w_end"])
        pmap = ir.class_prob_map()
        pmap["No Tumor"] = 0.0
        self.assertAlmostEqual(ir.class_prob_map()["No Tumor"], 0.95)
        self.assertAlmostEqual(ir.timing_breakdown()["total"], 5.0)

        m = SegmentationMeter()
        m.add_precomputed(0.8, 0.7, pred_empty=False, gt_empty=False)
        m.add_precomputed(0.6, 0.5, pred_empty=False, gt_empty=False)
        s = m.summary()
        self.assertAlmostEqual(s["dice"]["mean"], 0.7, places=6)
        self.assertAlmostEqual(s["iou"]["mean"], 0.6, places=6)

    def test_clean_clone_week8_clinical_disclaimer_passes_without_tuan8_dir(self) -> None:
        from unittest import mock
        import eval.audit_week8_final_crosscheck as w8

        repo = Path(__file__).resolve().parents[1]
        orig_is_dir = Path.is_dir

        def fake_is_dir(p: Path) -> bool:
            if p.as_posix().endswith("reports/tuan8"):
                return False
            return orig_is_dir(p)

        with mock.patch.object(Path, "is_dir", fake_is_dir):
            res = w8.audit_clinical_disclaimers(repo)
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(len(res["checks"]), 1)
        self.assertEqual(res["checks"][0]["file"], "README.md")


if __name__ == "__main__":
    unittest.main()
