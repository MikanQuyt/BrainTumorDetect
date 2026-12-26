"""Unit & regression tests covering Gate G1:
  - engine/_common.py (all helpers, 4.x<->5.x ViT-LoRA key remap, atomic I/O, Huy identity metadata)
  - engine/eval_week5_bao.py (load_vit_lora_brats, build_brats_pipeline, run_hardware_profiling CSV & merge restore)
  - engine/train_medsam_lora_bao.py (load_zeroshot_sam, atomic checkpoint save/resume roundtrip)
  - engine/train_vit_lora.py (CLI precedence over --config YAML)
  - models/cascaded_pipeline.py (from_checkpoints 4.x<->5.x + Huy model_state, thread-safety, NaN/Inf, prompt_override)
  - data/skull_crop.py & data/build_ds1_ds2.py (skull_crop_box, crop_with_mask, apply_clahe, assign_leak_free_splits)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import torch
from torch import nn
from transformers import ViTConfig

from data.build_ds1_ds2 import assign_leak_free_splits
from data.skull_crop import apply_clahe, binarize_mask, crop_with_mask, mask_to_box, skull_crop_box
from engine import eval_week5_bao, train_medsam_lora_bao, train_vit_lora
from engine._common import (
    clean_json,
    load_strict_trainable_weights,
    load_yaml_config,
    make_worker_init_fn,
    normalize_rel_path,
    parse_bool_flag,
    remap_vit_lora_state_dict,
    resolve_checkpoint_state_dict,
    safe_torch_load,
    save_json_atomic,
    save_torch_atomic,
    seed_everything,
    validate_device,
)
from models.cascaded_pipeline import BrainTumorCascadedPipeline, PipelineConfig
from models.medsam_lora import MedSamLoRA
from models.vit_lora import ViTLoRA


def _tiny_vit_config(num_layers: int = 2) -> ViTConfig:
    return ViTConfig(
        hidden_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        intermediate_size=64,
        image_size=224,
        patch_size=16,
    )


class _DummyAttention(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(x)
        return qkv[..., : x.shape[-1]]


class _DummyBlock(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.attn = _DummyAttention(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.attn(x)


class _DummyImageEncoder(nn.Module):
    def __init__(self, dim: int = 16, n_blocks: int = 2):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=16, stride=16)
        self.blocks = nn.ModuleList([_DummyBlock(dim) for _ in range(n_blocks)])
        self.neck = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        b, c, hh, ww = h.shape
        seq = h.flatten(2).transpose(1, 2)
        for blk in self.blocks:
            seq = blk(seq)
        return self.neck(seq.transpose(1, 2).reshape(b, c, hh, ww))


class _DummyPromptEncoder(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.dim = dim
        self.pe = nn.Parameter(torch.zeros(1, dim, 1, 1), requires_grad=False)

    def get_dense_pe(self) -> torch.Tensor:
        return self.pe

    def forward(self, points=None, boxes=None, masks=None):
        b = boxes.shape[0] if boxes is not None else 1
        dev = boxes.device if boxes is not None else self.pe.device
        sparse = torch.zeros(b, 2, self.dim, device=dev)
        dense = torch.zeros(b, self.dim, 1, 1, device=dev)
        return sparse, dense


class _DummyMaskDecoder(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.head = nn.Conv2d(dim, 1, kernel_size=1)

    def forward(self, image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings, multimask_output=False):
        out = self.head(image_embeddings + image_pe + dense_prompt_embeddings)
        return out, torch.ones(image_embeddings.shape[0], 1, device=image_embeddings.device)


class _MiniSAM(nn.Module):
    def __init__(self, dim: int = 16, n_blocks: int = 2):
        super().__init__()
        self.image_encoder = _DummyImageEncoder(dim=dim, n_blocks=n_blocks)
        self.prompt_encoder = _DummyPromptEncoder(dim=dim)
        self.mask_decoder = _DummyMaskDecoder(dim=dim)


def _to_t4_keys(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert transformers 5.x ViT-LoRA keys to transformers 4.x layout."""
    out = {}
    for k, v in sd.items():
        nk = k.replace(".layers.", ".encoder.layer.")
        nk = nk.replace(".attention.q_proj.", ".attention.attention.query.")
        nk = nk.replace(".attention.k_proj.", ".attention.attention.key.")
        nk = nk.replace(".attention.v_proj.", ".attention.attention.value.")
        out[nk] = v
    return out


class TestCommonHelpers(unittest.TestCase):
    def test_seed_worker_device_bool_and_path_helpers(self):
        seed_everything(123)
        wfn = make_worker_init_fn(123)
        wfn(2)
        self.assertEqual(validate_device("cpu"), "cpu")
        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError):
                validate_device("cuda:0")
        self.assertTrue(parse_bool_flag("yes"))
        self.assertTrue(parse_bool_flag(True))
        self.assertFalse(parse_bool_flag("0"))
        self.assertEqual(normalize_rel_path(r".\dataset\ds1\img.png"), "dataset/ds1/img.png")

    def test_clean_json_and_atomic_json_concurrent(self):
        payload = {
            "nan": float("nan"),
            "inf": float("inf"),
            "path": Path("a/b/c.txt"),
            "np_val": np.float32(1.5),
            "tensor": torch.tensor([1.0, float("nan")]),
        }
        cleaned = clean_json(payload)
        self.assertIsNone(cleaned["nan"])
        self.assertIsNone(cleaned["inf"])
        self.assertEqual(cleaned["tensor"][1], None)

        with tempfile.TemporaryDirectory() as tmpdir:
            dst = Path(tmpdir) / "out.json"
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda i: save_json_atomic(dst, {"idx": i, "nan": float("nan")}), range(12)))
            loaded = json.loads(dst.read_text(encoding="utf-8"))
            self.assertIn("idx", loaded)
            self.assertIsNone(loaded["nan"])
            self.assertEqual(list(Path(tmpdir).glob("*.tmp")), [])

    def test_save_torch_atomic_and_safe_torch_load_policies(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_p = Path(tmpdir) / "weights.pt"
            payload = {"state_dict": {"w": torch.randn(2, 2)}, "config": {"lora_r": 8}}
            save_torch_atomic(payload, ckpt_p)
            loaded = safe_torch_load(ckpt_p, map_location="cpu", allow_unsafe_fallback=False)
            self.assertIn("state_dict", loaded)
            self.assertTrue(torch.allclose(loaded["state_dict"]["w"], payload["state_dict"]["w"]))

            # Missing file raises FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                safe_torch_load(Path(tmpdir) / "does_not_exist.pt")

            # Object requiring pickle fallback fails safely by default and succeeds only with opt-in
            unsafe_p = Path(tmpdir) / "unsafe.pt"
            save_torch_atomic({"path_obj": Path("x/y"), "w": torch.ones(2)}, unsafe_p)
            with self.assertRaises(RuntimeError):
                safe_torch_load(unsafe_p, map_location="cpu", allow_unsafe_fallback=False)
            loaded_fb = safe_torch_load(unsafe_p, map_location="cpu", allow_unsafe_fallback=True)
            self.assertEqual(loaded_fb["path_obj"], Path("x/y"))

    def test_resolve_checkpoint_state_dict_formats_and_huy_identity(self):
        t = {"w": torch.zeros(3)}
        for key in ("state_dict", "model_state_dict", "model_state", "best_state", "model_trainable"):
            sd, cfg = resolve_checkpoint_state_dict({key: t, "config": {"lora_r": 4}})
            self.assertEqual(set(sd.keys()), {"w"})
            self.assertEqual(cfg["lora_r"], 4)

        sd_raw, cfg_raw = resolve_checkpoint_state_dict(t)
        self.assertEqual(set(sd_raw.keys()), {"w"})
        self.assertEqual(cfg_raw, {})

        # Huy Week 3/4 identity format
        huy_raw = {
            "format_version": 1,
            "model_state": t,
            "identity": {"dataset": "ds1", "task": "binary", "lora_r": 8, "config": {"model_name": "vit"}},
        }
        sd_h, cfg_h = resolve_checkpoint_state_dict(huy_raw)
        self.assertEqual(set(sd_h.keys()), {"w"})
        self.assertEqual(cfg_h["task"], "binary")
        self.assertEqual(cfg_h["lora_r"], 8)
        self.assertEqual(cfg_h["model_name"], "vit")

        with self.assertRaises(ValueError):
            resolve_checkpoint_state_dict({"empty": {}})

    def test_remap_vit_lora_state_dict_bidirectional_4x_5x(self):
        t4_q = "backbone.base_model.model.encoder.layer.0.attention.attention.query.lora_A.default.weight"
        t4_v = "backbone.base_model.model.encoder.layer.11.attention.attention.value.lora_B.default.weight"
        t5_q = "backbone.base_model.model.layers.0.attention.q_proj.lora_A.default.weight"
        t5_v = "backbone.base_model.model.layers.11.attention.v_proj.lora_B.default.weight"

        sd4 = {t4_q: torch.ones(4, 32), t4_v: torch.zeros(32, 4), "head.weight": torch.ones(2, 32)}
        mapped_to_5 = remap_vit_lora_state_dict(sd4, {t5_q, t5_v, "head.weight"})
        self.assertEqual(set(mapped_to_5.keys()), {t5_q, t5_v, "head.weight"})

        sd5 = {t5_q: torch.ones(4, 32), t5_v: torch.zeros(32, 4), "head.weight": torch.ones(2, 32)}
        mapped_to_4 = remap_vit_lora_state_dict(sd5, {t4_q, t4_v, "head.weight"})
        self.assertEqual(set(mapped_to_4.keys()), {t4_q, t4_v, "head.weight"})

    def test_load_strict_trainable_weights_guards_missing_and_unexpected(self):
        m = nn.Linear(4, 2)
        sd = {k: v.clone() for k, v in m.state_dict().items()}
        load_strict_trainable_weights(m, sd)

        with self.assertRaises(ValueError):
            load_strict_trainable_weights(m, {"weight": sd["weight"]})  # missing bias
        with self.assertRaises(ValueError):
            load_strict_trainable_weights(m, {**sd, "extra.param": torch.zeros(1)})
        load_strict_trainable_weights(m, {**sd, "extra.param": torch.zeros(1)}, allow_unexpected=True)

    def test_load_yaml_config_default_yaml_synced(self):
        self.assertEqual(load_yaml_config(None), {})
        cfg = load_yaml_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
        self.assertEqual(cfg["medsam_lora"]["lora_dropout"], 0.05)
        self.assertEqual(cfg["auto_prompt"]["alpha_cam"], 0.65)
        self.assertEqual(cfg["auto_prompt"]["beta_mult"], 0.35)
        self.assertEqual(cfg["app"]["mode"], "auto")
        self.assertIsNone(cfg["app"]["default_pixel_spacing_mm"])


class TestBaoLoadersAndProfiling(unittest.TestCase):
    def test_eval_week5_bao_load_vit_lora_brats_4cls_and_2cls_with_4x_keys(self):
        tiny_cfg = _tiny_vit_config(num_layers=2)
        src_4cls = ViTLoRA(
            num_classes=4, lora_r=4, lora_alpha=8, use_box_head=True, sfp_dim=32, pretrained=False, vit_config=tiny_cfg
        )
        sd4_t4 = _to_t4_keys(src_4cls.trainable_state_dict())

        def _fake_vit(*args, **kwargs):
            kwargs["pretrained"] = False
            kwargs["vit_config"] = tiny_cfg
            kwargs.pop("local_files_only", None)
            return ViTLoRA(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            ck_path = Path(tmpdir) / "vit_4cls_t4.pt"
            save_torch_atomic(
                {"state_dict": sd4_t4, "config": {"lora_r": 4, "lora_alpha": 8, "sfp_dim": 32}},
                ck_path,
            )
            with patch.object(eval_week5_bao, "ViTLoRA", side_effect=_fake_vit):
                loaded_vit, meta = eval_week5_bao.load_vit_lora_brats(ck_path)
            self.assertEqual(loaded_vit.num_classes, 2)
            self.assertTrue(meta["calibrated_2cls_from_4cls"])
            self.assertEqual(meta["sfp_dim"], 32)
            self.assertTrue(torch.allclose(loaded_vit.head.weight.detach(), src_4cls.head.weight.detach()[:2]))

    def test_eval_week5_bao_run_hardware_profiling_csv_and_merge_restore(self):
        tiny_cfg = _tiny_vit_config(num_layers=2)
        vit = ViTLoRA(
            num_classes=2, lora_r=4, lora_alpha=8, use_box_head=True, sfp_dim=32, pretrained=False, vit_config=tiny_cfg
        )
        medsam = MedSamLoRA(_MiniSAM(dim=16, n_blocks=2), lora_r=4, lora_alpha=8.0)
        # Start unmerged and verify run_hardware_profiling restores unmerged state
        medsam.unmerge_lora()
        pipe = BrainTumorCascadedPipeline(
            vit_model=vit,
            medsam_model=medsam,
            config=PipelineConfig(
                use_skull_crop=False,
                use_clahe=False,
                use_fp16=False,
                sam_image_size=64,
                enable_embedding_cache=False,
                merge_lora_weights=False,
            ),
            device="cpu",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            img = np.full((64, 64, 3), 120, dtype=np.uint8)
            msk = np.zeros((64, 64), dtype=np.uint8)
            msk[20:44, 20:44] = 255
            import cv2

            records = []
            for idx, has_t in enumerate((1, 1, 0)):
                ip = td / f"img_{idx}.png"
                mp = td / f"msk_{idx}.png"
                cv2.imwrite(str(ip), img)
                cv2.imwrite(str(mp), msk if has_t else np.zeros((64, 64), dtype=np.uint8))
                records.append({
                    "sample_idx": idx,
                    "case_id": "BraTS20_Training_001",
                    "slice": idx,
                    "has_tumor": has_t,
                    "gt_box": [20, 20, 44, 44] if has_t else None,
                    "img_path": ip,
                    "mask_path": mp if has_t else None,
                    "rel_img_path": ip.name,
                })
            ckpt_meta = {"vit": {"ckpt_bytes": 1024 * 1024}, "medsam_lora_bytes": 2 * 1024 * 1024}
            hw = eval_week5_bao.run_hardware_profiling(
                pipe, records, ckpt_meta=ckpt_meta, out_dir=td / "out", n_profile=3, warmup=1
            )
            csv_path = td / "out" / "hardware_profiling.csv"
            self.assertTrue(csv_path.is_file())
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 7)
            self.assertIn("succeeded", rows[0])
            self.assertEqual(len(hw["modes"]), 7)
            # Original unmerged state must be restored
            self.assertFalse(any(getattr(m, "merged", False) for m in pipe.medsam_model.modules()))

    def test_train_medsam_lora_bao_load_zeroshot_and_atomic_checkpoint_roundtrip(self):
        mini = _MiniSAM(dim=16, n_blocks=2)
        with tempfile.TemporaryDirectory() as tmpdir:
            base_p = Path(tmpdir) / "medsam_base.pth"
            save_torch_atomic(mini.state_dict(), base_p)

            with patch("segment_anything.sam_model_registry", {"vit_b": lambda checkpoint=None: _MiniSAM(dim=16, n_blocks=2)}):
                loaded = train_medsam_lora_bao.load_zeroshot_sam(
                    medsam_ckpt=base_p, pretrained=True, verify=False
                )
            for k, v in mini.state_dict().items():
                self.assertTrue(torch.allclose(loaded.state_dict()[k], v))

            # Verify save_torch_atomic(payload, path) + safe_torch_load(..., allow_unsafe_fallback=True)
            resume_p = Path(tmpdir) / "training_checkpoint.pt"
            model = MedSamLoRA(loaded, lora_r=4, lora_alpha=8.0)
            save_torch_atomic(
                {"epoch": 2, "best_dice": 0.85, "patience_cnt": 1, "history": [{"epoch": 1}], "model_trainable": model.trainable_state_dict()},
                resume_p,
            )
            st = safe_torch_load(resume_p, map_location="cpu", allow_unsafe_fallback=True)
            self.assertEqual(st["epoch"], 2)
            self.assertAlmostEqual(st["best_dice"], 0.85)


class TestTrainViTLoRAConfigPrecedence(unittest.TestCase):
    def test_cli_flags_override_yaml_config_both_argv_and_sys_argv(self):
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
        captured = {}

        def _fake_build(args, split=None, **kwargs):
            return [split]

        def _fake_train(args, train_ds, val_ds, test_ds, out_dir):
            captured["lora_r"] = args.lora_r
            captured["lora_alpha"] = args.lora_alpha
            return {}

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(train_vit_lora, "build_split_dataset", side_effect=_fake_build), patch.object(
                train_vit_lora, "train_single_split", side_effect=_fake_train
            ):
                # 1. Explicit argv with --flag val and --flag=val
                train_vit_lora.main(
                    ["--config", str(cfg_path), "--lora-r", "16", "--lora-alpha=32", "--device", "cpu", "--out", tmpdir]
                )
                self.assertEqual(captured["lora_r"], 16)
                self.assertEqual(captured["lora_alpha"], 32)

                # 2. argv=None reading sys.argv
                captured.clear()
                fake_sys = [
                    "train_vit_lora.py", "--config", str(cfg_path),
                    "--lora-r", "32", "--lora-alpha", "64", "--device", "cpu", "--out", tmpdir,
                ]
                with patch.object(sys, "argv", fake_sys):
                    train_vit_lora.main(None)
                self.assertEqual(captured["lora_r"], 32)
                self.assertEqual(captured["lora_alpha"], 64)

                # 3. No CLI override -> uses YAML defaults (8, 16)
                captured.clear()
                train_vit_lora.main(["--config", str(cfg_path), "--device", "cpu", "--out", tmpdir])
                self.assertEqual(captured["lora_r"], 8)
                self.assertEqual(captured["lora_alpha"], 16)


class TestPipelineLoadersConcurrencyAndEdgeCases(unittest.TestCase):
    def test_from_checkpoints_infers_2cls_4x_keys_and_huy_medsam_model_state(self):
        tiny_cfg = _tiny_vit_config(num_layers=2)
        vit_2cls = ViTLoRA(
            num_classes=2, lora_r=4, lora_alpha=8, use_box_head=False, pretrained=False, vit_config=tiny_cfg
        )
        sd_t4 = _to_t4_keys(vit_2cls.trainable_state_dict())

        mini_sam = _MiniSAM(dim=16, n_blocks=2)
        medsam = MedSamLoRA(mini_sam, lora_r=4, lora_alpha=8.0)

        def _fake_vit(*args, **kwargs):
            kwargs["pretrained"] = False
            kwargs["vit_config"] = tiny_cfg
            kwargs.pop("local_files_only", None)
            return ViTLoRA(*args, **kwargs)

        def _fake_medsam_from_ckpt(ckpt_path, lora_r=8, lora_alpha=None, lora_dropout=0.0, device="cpu", verify=True):
            return MedSamLoRA(_MiniSAM(dim=16, n_blocks=2), lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout).to(device)

        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            vit_p = td / "huy_ds1.pth"
            sam_lora_p = td / "huy_ds2_medsam.pth"
            # Huy format: model_state + identity (no top-level config/num_classes)
            save_torch_atomic(
                {"format_version": 1, "model_state": sd_t4, "identity": {"dataset": "ds1", "task": "binary"}},
                vit_p,
            )
            save_torch_atomic(
                {"format_version": 1, "model_state": medsam.trainable_state_dict(), "identity": {"lora_r": 4, "lora_alpha": 8.0}},
                sam_lora_p,
            )

            # Direct MedSamLoRA.load_checkpoint on model_state format
            ms_direct = MedSamLoRA(_MiniSAM(dim=16, n_blocks=2), lora_r=4, lora_alpha=8.0)
            ms_direct.load_checkpoint(sam_lora_p, map_location="cpu")

            # Direct ViTLoRA.load_lora_checkpoint on 4.x keys
            vit_direct = ViTLoRA(num_classes=2, lora_r=4, lora_alpha=8, use_box_head=False, pretrained=False, vit_config=tiny_cfg)
            vit_direct.load_lora_checkpoint(vit_p, map_location="cpu")

            with patch("models.cascaded_pipeline.ViTLoRA", side_effect=_fake_vit), patch.object(
                MedSamLoRA, "from_checkpoint", side_effect=_fake_medsam_from_ckpt
            ):
                pipe = BrainTumorCascadedPipeline.from_checkpoints(
                    vit_ckpt=vit_p,
                    medsam_base_ckpt=td / "unused.pth",
                    medsam_lora_ckpt=sam_lora_p,
                    num_classes=4,  # intentionally wrong default -> must auto-infer 2 from head.weight!
                    device="cpu",
                    verify_medsam_md5=False,
                )
            self.assertEqual(pipe.vit_model.num_classes, 2)
            self.assertEqual(pipe.vit_model.lora_r, 4)
            self.assertFalse(pipe.vit_model.use_box_head)

    def test_concurrent_predict_with_layercam_hooks_and_nan_inf_handling_and_override(self):
        tiny_cfg = _tiny_vit_config(num_layers=2)
        vit = ViTLoRA(
            num_classes=4, lora_r=4, lora_alpha=8, use_box_head=True, sfp_dim=32, pretrained=False, vit_config=tiny_cfg
        )
        medsam = MedSamLoRA(_MiniSAM(dim=16, n_blocks=2), lora_r=4, lora_alpha=8.0)
        pipe = BrainTumorCascadedPipeline(
            vit_model=vit,
            medsam_model=medsam,
            config=PipelineConfig(
                use_skull_crop=False,
                use_clahe=False,
                use_fp16=False,
                detection_threshold=0.0,
                prompt_mode="box",
                sam_image_size=64,
                enable_embedding_cache=True,
            ),
            device="cpu",
        )

        # 1. Concurrent predict with return_heatmap=True (exercises compute_layercam hooks under threads)
        rng = np.random.RandomState(7)
        imgs = [rng.randint(20, 220, size=(64, 64, 3), dtype=np.uint8) for _ in range(4)]

        def _worker(i: int):
            return pipe.predict(imgs[i], input_color="rgb", image_key=f"thr_{i}", return_heatmap=True)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_worker, range(4)))
        self.assertEqual(len(results), 4)
        for r in results:
            self.assertIsNotNone(r.fused_heatmap_1024)
            self.assertEqual(r.final_mask_orig.shape, (64, 64))

        # 2. All-NaN raises ValueError; partial NaN/Inf sanitizes with zero RuntimeWarning
        all_nan = np.full((64, 64, 3), np.nan, dtype=np.float32)
        with self.assertRaises(ValueError):
            pipe.predict(all_nan, input_color="rgb")

        partial_nan = imgs[0].astype(np.float32)
        partial_nan[0, 0, 0] = np.nan
        partial_nan[0, 1, 0] = np.inf
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res_nan = pipe.predict(partial_nan, input_color="rgb", bypass_cache=True)
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime_warns, [])
        self.assertEqual(res_nan.final_mask_orig.shape, (64, 64))

        # 3. prompt_override with points works even when config.prompt_mode == "box"
        res_ov = pipe.predict(
            imgs[0],
            input_color="rgb",
            prompt_override={
                "box_1024": [10.0, 10.0, 40.0, 40.0],
                "point_coords_1024": [[25.0, 25.0]],
                "point_labels": [1],
            },
        )
        self.assertEqual(res_ov.prompt_mode_used, "hybrid")
        self.assertIsNotNone(res_ov.point_coords_orig)

        # Mismatched points/labels rejected in both predict and resegment_with_prompt
        with self.assertRaises(ValueError):
            pipe.predict(
                imgs[0],
                input_color="rgb",
                prompt_override={
                    "box_1024": [10.0, 10.0, 40.0, 40.0],
                    "point_coords_1024": [[25.0, 25.0], [30.0, 30.0]],
                    "point_labels": [1],
                },
            )
        with self.assertRaises(ValueError):
            pipe.resegment_with_prompt(
                imgs[0],
                box_orig=[10.0, 10.0, 40.0, 40.0],
                point_coords_orig=[[25.0, 25.0]],
                point_labels=[1, 0],
            )
        # Empty point list falls back cleanly to box mode
        res_empty_pts = pipe.resegment_with_prompt(
            imgs[0], box_orig=[10.0, 10.0, 40.0, 40.0], point_coords_orig=[], point_labels=[]
        )
        self.assertEqual(res_empty_pts.prompt_mode_used, "box")
        self.assertIsNone(res_empty_pts.point_coords_orig)


class TestDataSkullCropAndSplitBuilder(unittest.TestCase):
    def test_skull_crop_apply_clahe_and_crop_with_mask(self):
        # Black background with bright skull ellipse
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[20:80, 25:75] = 180
        box, fb = skull_crop_box(img)
        self.assertFalse(fb)
        self.assertGreaterEqual(box[0], 20)
        self.assertLessEqual(box[2], 80)

        # All-zero image triggers fallback
        box_z, fb_z = skull_crop_box(np.zeros((64, 64, 3), dtype=np.uint8))
        self.assertTrue(fb_z)
        self.assertEqual(box_z, (0, 0, 64, 64))

        # RGBA CLAHE preserves alpha channel
        rgba = np.dstack([img, np.full((100, 100), 177, dtype=np.uint8)])
        eq_rgba = apply_clahe(rgba)
        self.assertEqual(eq_rgba.shape, (100, 100, 4))
        self.assertTrue(np.all(eq_rgba[..., 3] == 177))

        # crop_with_mask expands crop_box to retain mask outside bright region
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[5:15, 5:15] = 1
        img_c, mask_c, cbox, info = crop_with_mask(img, mask)
        self.assertTrue(info["expanded_for_mask"])
        self.assertEqual(int(mask_c.sum()), int(mask.sum()))
        self.assertEqual(mask_to_box(binarize_mask(mask * 255)), [5, 5, 15, 15])
        self.assertEqual(img_c.shape[:2], mask_c.shape)

    def test_assign_leak_free_splits_groups_duplicates_and_warns_label_conflict(self):
        records = []
        for i in range(20):
            records.append({
                "img_path": f"img_{i}.png",
                "has_tumor": i % 2,
                "sub_class_label": i % 2,
                "raw_pixel_sha256": f"raw_{i // 2}",  # pairs of exact duplicates
                "crop_pixel_sha256": f"crop_{i // 2}",
                "split": None,
                "fold": None,
            })
        # Inject a label conflict inside group raw_0 (idx 0 vs idx 1)
        records[1]["has_tumor"] = 1
        records[1]["sub_class_label"] = 1
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assign_leak_free_splits(records, is_ds1=True, seed=42)
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))

        # Every exact duplicate pair must share identical split and fold
        for g in range(10):
            self.assertEqual(records[2 * g]["split"], records[2 * g + 1]["split"])
            self.assertEqual(records[2 * g]["fold"], records[2 * g + 1]["fold"])


if __name__ == "__main__":
    unittest.main()
