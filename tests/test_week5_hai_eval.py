"""Unit tests cho nhiệm vụ Tuần 5 (Nguyễn Thanh Hải):
  1. Kiểm định ViTLoRA (return_dict=True) thật chạy qua BrainTumorCascadedPipeline + ViTDetBoxHead.
  2. Kiểm định luồng End-to-End Test BRISC 2025 (900 mẫu quy chuẩn: đa lớp + định vị Box + Raw/Postprocess + per-class).
  3. Kiểm định False Positive Test trên ảnh No Tumor (quét ngưỡng τ, đối chứng No Gate, xuất báo cáo & biểu đồ).
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import torch
from transformers import ViTConfig, ViTModel

from engine.eval_week5_hai import (
    _build_markdown_report,
    _plot_week5_figures,
    evaluate_end_to_end,
    evaluate_false_positives,
    load_records,
)
from models.cascaded_pipeline import BrainTumorCascadedPipeline, PipelineConfig
from models.vit_lora import ViTLoRA
from tests.test_bao_week4 import _MiniSAM
from tests.test_cascaded_pipeline import _CountingMedSamLoRA, _StubViTClassifier, _make_synthetic_mri
from utils.postprocess import PostProcessConfig


class _SwitchableViT(torch.nn.Module):
    """Stub ViT cho phép định sẵn logits theo độ sáng cực đại của ảnh để test cả TP lẫn FP."""

    def __init__(self):
        super().__init__()
        self.input_norm = "imagenet"

    def forward(self, x: torch.Tensor, return_dict: bool = False, **kwargs):
        # Ảnh có u trong test được vẽ tâm sáng (~230/255) còn ảnh lành ~110/255
        bs = x.shape[0]
        # Kiểm tra độ lệch chuẩn / max theo batch để suy ra có vùng sáng bất thường hay không
        is_bright = (x.amax(dim=(1, 2, 3)) > 1.8).tolist()
        logits_list = []
        for idx, b in enumerate(is_bright):
            if b:
                # Lần lượt gán các lớp glioma/meningioma/pituitary dựa vào chỉ số hoặc tạo xác suất cao
                logits_list.append([-3.0, 4.0, 0.2, 0.1])
            else:
                logits_list.append([3.0, -0.5, -0.5, -0.5])
        logits = torch.tensor(logits_list, dtype=torch.float32, device=x.device)
        boxes = torch.tensor([[0.30, 0.30, 0.70, 0.70]], dtype=torch.float32, device=x.device).expand(bs, -1)
        if return_dict:
            return {"logits": logits, "pred_boxes": boxes}
        return logits


class TestWeek5HaiEval(unittest.TestCase):
    def test_real_vit_lora_triggers_box_head_in_cascaded_pipeline(self):
        cfg = ViTConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            image_size=224,
            patch_size=16,
        )
        cfg._attn_implementation = "eager"
        backbone = ViTModel(cfg, add_pooling_layer=False)
        vit = ViTLoRA(num_classes=4, lora_r=4, lora_alpha=8, use_box_head=True, pretrained=False, backbone=backbone)
        # Ép head luôn dự đoán Có u để chắc chắn kích hoạt Nhánh 2
        with torch.no_grad():
            vit.head.weight.zero_()
            vit.head.bias.copy_(torch.tensor([-5.0, 4.0, 0.0, 0.0]))

        sam = _MiniSAM(dim=32, depth=4, out_ch=16, grid=16)
        medsam = _CountingMedSamLoRA(sam, lora_r=4)
        pipe = BrainTumorCascadedPipeline(
            vit_model=vit,
            medsam_model=medsam,
            config=PipelineConfig(sam_image_size=64, use_skull_crop=False, use_clahe=False),
            device="cpu",
        )
        img = _make_synthetic_mri(128, 128, with_bright_tumor=True)
        res = pipe.predict(img, input_color="rgb", prompt_mode="hybrid")
        self.assertTrue(res.has_tumor)
        self.assertIsNotNone(res.box_orig)
        self.assertEqual(medsam.encode_calls, 1)
        self.assertEqual(medsam.decode_calls, 1)

    def test_end_to_end_and_false_positive_evaluation_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "imgs"
            msk_dir = root / "masks"
            img_dir.mkdir()
            msk_dir.mkdir()

            records = []
            # 1 mẫu no_tumor + 3 mẫu có u (glioma, meningioma, pituitary)
            specs = [
                ("nt_0.png", 0, 0, False),
                ("gl_1.png", 1, 1, True),
                ("me_2.png", 1, 2, True),
                ("pi_3.png", 1, 3, True),
            ]
            for name, has_t, sub_l, bright in specs:
                rgb = _make_synthetic_mri(128, 128, with_bright_tumor=bright)
                ip = img_dir / name
                cv2.imwrite(str(ip), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                mp = None
                gt_box = None
                if has_t:
                    msk = np.zeros((128, 128), dtype=np.uint8)
                    msk[44:84, 48:88] = 255
                    mp = msk_dir / name
                    cv2.imwrite(str(mp), msk)
                    gt_box = [48, 44, 88, 84]
                records.append({
                    "dataset": "brisc2025",
                    "img_path": f"imgs/{name}",
                    "mask_path": f"masks/{name}" if mp else None,
                    "has_mask": mp is not None,
                    "has_tumor": has_t,
                    "sub_class_label": sub_l,
                    "gt_box": gt_box,
                    "split": "test",
                })

            ann_p = root / "ds3_test.json"
            ann_p.write_text(json.dumps(records), encoding="utf-8")

            loaded_all = load_records(ann_p, root=root, split="test", only_no_tumor=False)
            loaded_nt = load_records(ann_p, root=root, split="test", only_no_tumor=True)
            self.assertEqual(len(loaded_all), 4)
            self.assertEqual(len(loaded_nt), 1)

            sam = _MiniSAM(dim=32, depth=4, out_ch=16, grid=16)
            medsam = _CountingMedSamLoRA(sam, lora_r=4)
            cfg = PipelineConfig(
                sam_image_size=64,
                use_skull_crop=False,
                use_clahe=False,
                detection_threshold=0.35,
                enable_embedding_cache=True,
                postprocess=PostProcessConfig(opening_kernel=3, closing_kernel=3, min_area_px=4),
            )
            pipe = BrainTumorCascadedPipeline(_SwitchableViT(), medsam, config=cfg, device="cpu")

            e2e = evaluate_end_to_end(
                pipe,
                loaded_all,
                prompt_modes=("hybrid", "box"),
                save_visuals_dir=root / "vis_e2e",
            )
            self.assertEqual(e2e["n_total"], 4)
            self.assertEqual(e2e["n_tumor"], 3)
            self.assertEqual(e2e["n_no_tumor"], 1)
            self.assertIn("hybrid", e2e["segmentation_by_prompt_mode"])
            self.assertIn("box", e2e["segmentation_by_prompt_mode"])
            # Nhờ ImageEmbeddingCache, 3 mẫu có u chỉ encode đúng 3 lần dù đánh giá cả 2 prompt mode!
            self.assertEqual(medsam.encode_calls, 3)
            self.assertEqual(medsam.decode_calls, 6)
            self.assertEqual(set(e2e["segmentation_by_prompt_mode"]["hybrid"]["per_class"].keys()), {"glioma", "meningioma", "pituitary"})

            # Kiểm thử False Positive sweep với mô hình luôn báo xác suất u ~ 0.45 trên 1 mẫu lành để kiểm tra ngưỡng 0.35 vs 0.50
            pipe_fp = BrainTumorCascadedPipeline(
                _StubViTClassifier([0.2, 0.0, 0.0, 0.0]),  # P(No Tumor) ~ 0.30 -> P(Tumor) ~ 0.70 > 0.50 & < 0.80
                _CountingMedSamLoRA(_MiniSAM(dim=32, depth=4, out_ch=16, grid=16), lora_r=4),
                config=cfg,
                device="cpu",
            )
            fp_res = evaluate_false_positives(
                pipe_fp,
                loaded_nt,
                dataset_label="BRISC2025_Test",
                thresholds=(0.35, 0.50, 0.65, 0.80),
                no_gate_limit=1,
                save_fp_visuals_dir=root / "vis_fp",
            )
            sweep = {r["threshold"]: r for r in fp_res["threshold_sweep"]}
            self.assertEqual(sweep[0.35]["fp_stage1_count"], 1)
            self.assertEqual(sweep[0.80]["fp_stage1_count"], 0)
            self.assertEqual(sweep[0.80]["specificity_pct"], 100.0)
            self.assertIsNotNone(fp_res["no_gate_baseline"])

            figs = _plot_week5_figures(e2e, [fp_res], root / "figs")
            self.assertEqual(len(figs), 3)
            md = _build_markdown_report(e2e, [fp_res], cfg, root / "BAO_CAO_TUAN5_HAI.md")
            self.assertIn("Kiểm thử False Positive", md)
            self.assertTrue((root / "BAO_CAO_TUAN5_HAI.md").exists())


if __name__ == "__main__":
    unittest.main()
