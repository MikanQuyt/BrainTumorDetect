"""Comprehensive QA & Integration Tests for FastAPI MRI Studio Server (`app/api_server.py`).

Covers all 10 mandatory Week 7 QA cases plus real LayerCAM heatmap forwarding,
sample allowlist security, and real local-weight BRISC 2025 held-out inference.
"""
from __future__ import annotations

import base64
import io
from pathlib import Path
import unittest

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import torch
from torch import nn

from app.api_server import create_app
from app.inference_service import AutoInferenceService, InferenceConfig
from app.ui_adapter import StudioBackendAdapter
from models.cascaded_pipeline import BrainTumorCascadedPipeline


class _DummyViT(nn.Module):
    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.input_norm = "imagenet"
        self.num_classes = num_classes
        self._p = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, return_dict: bool = False):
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
        return {"logits": logits, "pred_boxes": boxes} if return_dict else logits


class _DummyMedSAM(nn.Module):
    def __init__(self, empty_mask: bool = False):
        super().__init__()
        self._p = nn.Parameter(torch.zeros(1))
        self.empty_mask = empty_mask

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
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
        if not self.empty_mask:
            for i in range(b):
                x0, y0, x1, y1 = [int(round(float(v))) for v in boxes_1024[i].detach().cpu().tolist()]
                x0, y0 = max(0, min(x0, w - 1)), max(0, min(y0, h - 1))
                x1, y1 = max(x0 + 1, min(x1, w)), max(y0 + 1, min(y1, h))
                logits[i, 0, y0:y1, x0:x1] = 6.0
        return logits


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    if arr.ndim == 2:
        Image.fromarray(arr).save(buf, format="PNG")
    else:
        Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_client(*, empty_mask: bool = False, fail_msg: str | None = None) -> TestClient:
    vit = _DummyViT(num_classes=4)
    medsam = _DummyMedSAM(empty_mask=empty_mask)
    cfg = InferenceConfig(
        preprocess_mode="preprocessed",
        detection_threshold=0.35,
        prompt_mode="box",
        use_fp16=False,
        enable_embedding_cache=True,
        cache_max_size=8,
    )
    pipe_cfg = cfg.to_pipeline_config()
    pipe_cfg.sam_image_size = 64
    pipe = BrainTumorCascadedPipeline(vit_model=vit, medsam_model=medsam, config=pipe_cfg, device="cpu")
    svc = AutoInferenceService(pipeline=pipe, config=cfg, preset_name="brisc2025")

    if fail_msg is not None:
        class _FailSvc:
            config = svc.config
            preset_name = "brisc2025"
            medsam_weight_source = "medsam_lora"
            pipeline = svc.pipeline
            device = "cpu"

            def predict_image(self, *args, **kwargs):
                raise RuntimeError(fail_msg)

            def cache_stats(self):
                return {"size": 0, "hits": 0, "misses": 0}

        adapter = StudioBackendAdapter(preloaded_services={"brisc2025": _FailSvc()})  # type: ignore[dict-item]
    else:
        adapter = StudioBackendAdapter(preloaded_services={"brisc2025": svc})

    app = create_app(adapter=adapter, repo_root=Path(".").resolve(), device="cpu", local_files_only=True)
    return TestClient(app)


class TestWeek7FastApiServer(unittest.TestCase):
    def test_health_presets_and_sample_allowlist_security(self):
        client = _make_client()
        r_health = client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertTrue(r_health.json()["ok"])

        r_presets = client.get("/api/presets")
        self.assertEqual(r_presets.status_code, 200)
        data = r_presets.json()
        self.assertEqual({p["key"] for p in data["presets"]}, {"brisc2025", "indk214", "navoneel", "brats2020"})

        # Path traversal / unknown sample must be rejected with 404
        r_bad = client.get("/api/samples/../../etc/passwd/image")
        self.assertIn(r_bad.status_code, (400, 404))
        r_unk = client.get("/api/samples/not_a_real_sample/image")
        self.assertEqual(r_unk.status_code, 404)

    def test_tc01_tumor_and_tc10_area_precision(self):
        client = _make_client()
        img_bytes = _png_bytes(np.full((128, 160, 3), 210, dtype=np.uint8))

        # Uncalibrated -> area_mm2 strictly null
        r_uncal = client.post(
            "/api/analyze",
            files={"file": ("tumor.png", img_bytes, "image/png")},
            data={"preset": "brisc2025", "include_heatmap": "false"},
        )
        self.assertEqual(r_uncal.status_code, 200, r_uncal.text)
        body = r_uncal.json()
        self.assertTrue(body["ok"])
        self.assertTrue(body["has_tumor"])
        self.assertFalse(body["early_exit"])
        self.assertGreater(body["area_px"], 0)
        self.assertIsNone(body["area_mm2"])
        self.assertFalse(body["is_calibrated"])
        self.assertEqual(body["orig_shape"], [128, 160])
        self.assertIsNotNone(body["original_png_b64"])
        self.assertIsNotNone(body["mask_png_b64"])

        # Decode mask and verify exact integer pixel match
        mask_arr = np.array(Image.open(io.BytesIO(base64.b64decode(body["mask_png_b64"]))))
        self.assertEqual(mask_arr.shape, (128, 160))
        self.assertEqual(int((mask_arr > 0).sum()), body["area_px"])

        # Anisotropic spacing (0.5, 1.5) -> area_mm2 == area_px * 0.75
        r_cal = client.post(
            "/api/analyze",
            files={"file": ("tumor.png", img_bytes, "image/png")},
            data={"preset": "brisc2025", "dy_mm": "0.5", "dx_mm": "1.5", "include_heatmap": "false"},
        )
        self.assertEqual(r_cal.status_code, 200)
        bcal = r_cal.json()
        self.assertTrue(bcal["is_calibrated"])
        self.assertAlmostEqual(bcal["area_mm2"], body["area_px"] * 0.75, places=4)

        # Negative spacing -> 400 INVALID_SPACING
        r_bad_sp = client.post(
            "/api/analyze",
            files={"file": ("tumor.png", img_bytes, "image/png")},
            data={"preset": "brisc2025", "dy_mm": "-1", "dx_mm": "1"},
        )
        self.assertEqual(r_bad_sp.status_code, 400)
        self.assertEqual(r_bad_sp.json()["error_code"], "INVALID_SPACING")

    def test_tc02_no_tumor_early_exit(self):
        client = _make_client()
        dark_bytes = _png_bytes(np.zeros((96, 96, 3), dtype=np.uint8))
        r = client.post(
            "/api/analyze",
            files={"file": ("clean.png", dark_bytes, "image/png")},
            data={"preset": "brisc2025", "include_heatmap": "true"},
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body["early_exit"])
        self.assertFalse(body["has_tumor"])
        self.assertEqual(body["area_px"], 0)
        self.assertIsNone(body["box_orig_clipped"])
        self.assertIsNone(body["heatmap_png_b64"])
        self.assertFalse(body["heatmap_available"])

    def test_tc03_tc04_invalid_and_corrupt_files(self):
        client = _make_client()
        r_txt = client.post("/api/inspect", files={"file": ("notes.txt", b"hello", "text/plain")})
        self.assertEqual(r_txt.status_code, 400)
        self.assertEqual(r_txt.json()["error_code"], "UNSUPPORTED_FORMAT")

        r_zero = client.post("/api/analyze", files={"file": ("empty.png", b"", "image/png")}, data={"preset": "brisc2025"})
        self.assertEqual(r_zero.status_code, 400)
        self.assertEqual(r_zero.json()["error_code"], "CORRUPT_IMAGE")

        r_bad = client.post("/api/analyze", files={"file": ("broken.png", b"not-a-png", "image/png")}, data={"preset": "brisc2025"})
        self.assertEqual(r_bad.status_code, 400)
        self.assertEqual(r_bad.json()["error_code"], "CORRUPT_IMAGE")

    def test_tc05_tc06_tiny_and_memory_bomb_guard(self):
        client = _make_client()
        tiny_bytes = _png_bytes(np.full((12, 12, 3), 210, dtype=np.uint8))
        r_tiny = client.post(
            "/api/analyze",
            files={"file": ("tiny.png", tiny_bytes, "image/png")},
            data={"preset": "brisc2025", "include_heatmap": "false"},
        )
        self.assertEqual(r_tiny.status_code, 200)
        self.assertEqual(r_tiny.json()["orig_shape"], [12, 12])

        # 10000x10000 (>64 MP) must be blocked cleanly pre-decode
        buf = io.BytesIO()
        Image.new("L", (10000, 10000), color=0).save(buf, format="PNG", compress_level=1)
        r_bomb = client.post("/api/inspect", files={"file": ("bomb.png", buf.getvalue(), "image/png")})
        self.assertEqual(r_bomb.status_code, 400)
        self.assertEqual(r_bomb.json()["error_code"], "IMAGE_TOO_LARGE")

    def test_tc07_empty_mask_and_tc08_inference_failure(self):
        c_empty = _make_client(empty_mask=True)
        img_bytes = _png_bytes(np.full((96, 96, 3), 210, dtype=np.uint8))
        r_empty = c_empty.post(
            "/api/analyze",
            files={"file": ("empty_mask.png", img_bytes, "image/png")},
            data={"preset": "brisc2025", "include_heatmap": "false"},
        )
        self.assertEqual(r_empty.status_code, 200)
        be = r_empty.json()
        self.assertTrue(be["has_tumor"])
        self.assertTrue(be["mask_is_empty"])
        self.assertEqual(be["area_px"], 0)
        self.assertIsNone(be["box_orig_clipped"])

        c_fail = _make_client(fail_msg="Simulated CUDA OOM")
        r_fail = c_fail.post("/api/analyze", files={"file": ("oom.png", img_bytes, "image/png")}, data={"preset": "brisc2025"})
        self.assertEqual(r_fail.status_code, 500)
        self.assertEqual(r_fail.json()["error_code"], "INFERENCE_ERROR")
        self.assertIn("Simulated CUDA OOM", r_fail.json()["error_message"])

    def test_real_brisc2025_api_with_layercam_heatmap(self):
        root = Path(".").resolve()
        vit_ckpt = root / "checkpoints/tuan3/hai/multiclass/best_lora.pt"
        medsam_ckpt = root / "checkpoints/medsam_vit_b.pth"
        if not (vit_ckpt.is_file() and medsam_ckpt.is_file()):
            self.skipTest("Local real BRISC2025 checkpoints not available")

        app = create_app(repo_root=root, device="cpu", local_files_only=True)
        client = TestClient(app)
        presets_data = client.get("/api/presets").json()
        glioma_sample = next(
            (s for s in presets_data["samples"] if s["preset"] == "brisc2025" and s["expected_class"] == "Glioma"),
            None,
        )
        notumor_sample = next(
            (s for s in presets_data["samples"] if s["preset"] == "brisc2025" and s["expected_class"] == "No Tumor"),
            None,
        )
        if not glioma_sample or not notumor_sample:
            self.skipTest("Curated BRISC2025 samples not present on disk")

        # 1. Real Glioma with LayerCAM heatmap requested
        r_gl = client.post(
            "/api/analyze",
            data={"sample_id": glioma_sample["id"], "preset": "brisc2025", "include_heatmap": "true"},
        )
        self.assertEqual(r_gl.status_code, 200, r_gl.text)
        gl = r_gl.json()
        self.assertTrue(gl["has_tumor"])
        self.assertEqual(gl["pred_label"], "Glioma")
        self.assertGreater(gl["area_px"], 100)
        self.assertTrue(gl["heatmap_available"])
        self.assertIsNotNone(gl["heatmap_png_b64"])

        # 2. Real No Tumor Early Exit -> no heatmap, 0 px
        r_nt = client.post(
            "/api/analyze",
            data={"sample_id": notumor_sample["id"], "preset": "brisc2025", "include_heatmap": "true"},
        )
        self.assertEqual(r_nt.status_code, 200, r_nt.text)
        nt = r_nt.json()
        self.assertTrue(nt["early_exit"])
        self.assertEqual(nt["area_px"], 0)
        self.assertFalse(nt["heatmap_available"])
        self.assertIsNone(nt["heatmap_png_b64"])


if __name__ == "__main__":
    unittest.main()
