"""Kiểm thử kiến trúc MedSAM-LoRA, LoRAQkvLinear, BinaryDiceBCELoss và đối sánh Tuần 4."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.train_medsam_lora import compare_week2_vs_week4, jitter_boxes_1024  # noqa: E402
from models.medsam_lora import LoRALinear, LoRAQkvLinear, MedSAMLoRA  # noqa: E402
from utils.losses import BinaryDiceBCELoss, DiceLoss  # noqa: E402


class TestLoRAQkvAndLinear(unittest.TestCase):
    def test_lora_qkv_initial_zero_delta_grad_and_merge(self):
        torch.manual_seed(0)
        base_qkv = torch.nn.Linear(16, 48)
        x = torch.randn(2, 5, 16)
        ref_out = base_qkv(x).detach()

        lora_qkv = LoRAQkvLinear(base_qkv, r=4, lora_alpha=8, lora_dropout=0.0)
        # B được khởi tạo bằng 0 -> bước đầu khớp chính xác lớp gốc
        torch.testing.assert_close(lora_qkv(x), ref_out, atol=1e-6, rtol=1e-5)

        # Kiểm tra đóng băng gốc & chỉ cập nhật nhánh LoRA Q/V
        self.assertFalse(lora_qkv.qkv.weight.requires_grad)
        self.assertTrue(lora_qkv.lora_A_q.weight.requires_grad)
        self.assertTrue(lora_qkv.lora_B_v.weight.requires_grad)

        opt = torch.optim.SGD([p for p in lora_qkv.parameters() if p.requires_grad], lr=0.1)
        for _ in range(3):
            opt.zero_grad()
            loss = (lora_qkv(x) - 1.0).pow(2).mean()
            loss.backward()
            opt.step()

        out_before_merge = lora_qkv(x).detach()
        # K slice [16:32] không bị sửa đổi trong forward
        torch.testing.assert_close(out_before_merge[..., 16:32], ref_out[..., 16:32], atol=1e-6, rtol=1e-5)
        # Q và V đã thay đổi
        self.assertFalse(torch.allclose(out_before_merge[..., :16], ref_out[..., :16]))
        self.assertFalse(torch.allclose(out_before_merge[..., 32:], ref_out[..., 32:]))

        # Hợp nhất LoRA -> đầu ra phải giống hệt
        lora_qkv.merge_lora()
        out_after_merge = lora_qkv(x).detach()
        torch.testing.assert_close(out_before_merge, out_after_merge, atol=1e-5, rtol=1e-4)

        lora_qkv.unmerge_lora()
        torch.testing.assert_close(out_before_merge, lora_qkv(x).detach(), atol=1e-5, rtol=1e-4)

    def test_lora_linear_merge_equivalence(self):
        torch.manual_seed(1)
        base = torch.nn.Linear(12, 12)
        mod = LoRALinear(base, r=4, lora_alpha=8, lora_dropout=0.0)
        with torch.no_grad():
            mod.lora_B.weight.normal_(0.0, 0.1)
        x = torch.randn(3, 12)
        y1 = mod(x).detach()
        mod.merge_lora()
        y2 = mod(x).detach()
        torch.testing.assert_close(y1, y2, atol=1e-5, rtol=1e-4)


class TestMedSAMLoRAModel(unittest.TestCase):
    def test_encoder_lora_injection_decoder_modes_and_checkpoint_roundtrip(self):
        model_full = MedSAMLoRA(pretrained=False, lora_r=4, lora_alpha=8, decoder_mode="full")
        summary = model_full.parameter_summary()
        self.assertEqual(summary["num_encoder_lora_blocks"], 12)
        self.assertGreater(summary["encoder_lora_params"], 0)
        self.assertGreater(summary["decoder_trainable_params"], 0)
        self.assertLess(summary["trainable_pct"], 10.0)

        # Kiểm tra prompt_encoder đóng băng hoàn toàn
        self.assertFalse(any(p.requires_grad for p in model_full.sam.prompt_encoder.parameters()))
        # Kiểm tra gốc image_encoder (ngoài lora_) đóng băng
        for name, p in model_full.sam.image_encoder.named_parameters():
            if "lora_" not in name:
                self.assertFalse(p.requires_grad, f"{name} lẽ ra phải bị đóng băng")

        # Lưu và nạp lại checkpoint gọn nhẹ
        with tempfile.TemporaryDirectory() as d:
            ckpt_path = Path(d) / "medsam_lora.pt"
            with torch.no_grad():
                model_full.encoder_lora_layers[0].lora_B_q.weight.fill_(0.05)
            model_full.save_checkpoint(ckpt_path, extra={"epoch": 3})
            self.assertLess(ckpt_path.stat().st_size, 30 * 1024 * 1024)

            reloaded = MedSAMLoRA(pretrained=False, lora_r=4, lora_alpha=8, decoder_mode="full")
            meta = reloaded.load_checkpoint(ckpt_path)
            self.assertEqual(meta["extra"]["epoch"], 3)
            torch.testing.assert_close(
                reloaded.encoder_lora_layers[0].lora_B_q.weight,
                model_full.encoder_lora_layers[0].lora_B_q.weight,
            )

        # Kiểm tra chế độ decoder_mode="lora" và "frozen"
        model_lora_dec = MedSAMLoRA(pretrained=False, lora_r=4, lora_alpha=8, decoder_mode="lora")
        self.assertGreater(len(model_lora_dec.decoder_lora_layers), 0)
        model_frozen_dec = MedSAMLoRA(pretrained=False, lora_r=4, lora_alpha=8, decoder_mode="frozen")
        self.assertEqual(model_frozen_dec.parameter_summary()["decoder_trainable_params"], 0)


class TestMedSAMLoRALossAndEval(unittest.TestCase):
    def test_binary_dice_bce_loss_decreases(self):
        torch.manual_seed(0)
        logits = torch.zeros(2, 1, 32, 32, requires_grad=True)
        target = torch.zeros(2, 32, 32)
        target[:, 8:24, 8:24] = 1.0

        crit = BinaryDiceBCELoss(dice_weight=1.0, bce_weight=1.0)
        l0 = crit(logits, target)["loss"].item()
        opt = torch.optim.SGD([logits], lr=2.0)
        for _ in range(10):
            opt.zero_grad()
            loss = crit(logits, target)["loss"]
            loss.backward()
            opt.step()
        l1 = crit(logits, target)["loss"].item()
        self.assertLess(l1, l0)
        self.assertFalse(np.isnan(DiceLoss()(logits, target).item()))

    def test_jitter_boxes_stays_in_bounds(self):
        boxes = torch.tensor([[10.0, 20.0, 200.0, 300.0], [0.0, 0.0, 1024.0, 1024.0]])
        out = jitter_boxes_1024(boxes, jitter_ratio=0.1)
        self.assertTrue((out >= 0.0).all() and (out <= 1024.0).all())
        self.assertTrue((out[:, 2] > out[:, 0]).all() and (out[:, 3] > out[:, 1]).all())

    def test_compare_week2_vs_week4_outputs_files(self):
        zs_res = {
            "per_sample": [
                {"dice": 0.78, "iou": 0.65, "hd95": 18.0},
                {"dice": 0.80, "iou": 0.68, "hd95": 15.0},
                {"dice": 0.75, "iou": 0.61, "hd95": 22.0},
            ],
            "hd95_n_undefined": 0,
        }
        lora_res = {
            "per_sample": [
                {"dice": 0.86, "iou": 0.76, "hd95": 10.0},
                {"dice": 0.88, "iou": 0.79, "hd95": 8.0},
                {"dice": 0.84, "iou": 0.73, "hd95": 12.0},
            ],
            "hd95_n_undefined": 0,
        }
        records = [{"case_id": f"c{i}", "img_path": f"c{i}_z001.png", "slice": i} for i in range(3)]
        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d)
            comp = compare_week2_vs_week4(zs_res, lora_res, records, out_dir)
            self.assertGreater(comp["dice"]["delta_mean"], 0.05)
            self.assertLess(comp["hd95"]["delta_mean"], -5.0)
            self.assertTrue((out_dir / "comparison_week2_vs_week4.csv").exists())
            self.assertTrue((out_dir / "comparison_week2_vs_week4.json").exists())
            self.assertTrue((out_dir / "week4_dice_hd95_comparison.png").exists())


if __name__ == "__main__":
    unittest.main()
