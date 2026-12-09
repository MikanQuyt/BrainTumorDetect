"""Pipeline hợp nhất hai nhánh (Tuần 5): Cắt sọ -> ViT-LoRA (Ngắt sớm / Hybrid Prompt) -> MedSAM-LoRA -> Hậu xử lý.

Tối ưu suy luận:
  * FP16 (`torch.amp.autocast("cuda", dtype=torch.float16)`) khi chạy trên GPU CUDA.
  * Image Embedding Caching (LRU cache theo SHA-256 ảnh): tái sử dụng trực tiếp embedding `(1, 256, 64, 64)`
    của Image Encoder khi thay đổi lời nhắc, ngưỡng hoặc tái phân vùng trên cùng lát cắt MRI.
  * Early Exit (Ngắt sớm): bỏ qua hoàn toàn Auto-Prompt, MedSAM-LoRA và hậu xử lý khi `P(Tumor) < threshold`.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, field
import hashlib
import inspect
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from data.skull_crop import apply_clahe, skull_crop_box
from models.auto_prompt import AutoPromptGenerator, IMAGENET_MEAN, IMAGENET_STD
from models.medsam_lora import MedSamLoRA, extract_peak_points
from models.vit_lora import ViTLoRA, pad_normalized_boxes
from utils.postprocess import (
    PostProcessConfig,
    map_box_to_original,
    map_mask_to_original,
    map_points_to_original,
    map_prob_to_original,
    morphological_postprocess,
)

__all__ = [
    "ImageEmbeddingCache",
    "PipelineConfig",
    "PipelineResult",
    "BrainTumorCascadedPipeline",
]


class ImageEmbeddingCache:
    """Bộ nhớ đệm LRU lưu `image_embeddings` của MedSAM Image Encoder theo khóa băm ảnh."""

    def __init__(self, max_size: int = 64, store_on_cpu: bool = False):
        if max_size < 0:
            raise ValueError("max_size phải >= 0")
        self.max_size = int(max_size)
        self.store_on_cpu = bool(store_on_cpu)
        self._store: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str, device: torch.device | str) -> torch.Tensor | None:
        if self.max_size == 0 or key not in self._store:
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        emb = self._store[key]
        return emb.to(device, non_blocking=True) if str(emb.device) != str(device) else emb

    def put(self, key: str, embedding: torch.Tensor) -> None:
        if self.max_size == 0:
            return
        val = embedding.detach().cpu() if self.store_on_cpu else embedding.detach()
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = val
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def invalidate(self, key: str) -> bool:
        return self._store.pop(key, None) is not None

    def clear(self) -> None:
        self._store.clear()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._store)

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "size": len(self._store),
            "max_size": self.max_size,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
            "store_on_cpu": self.store_on_cpu,
        }


@dataclass
class PipelineConfig:
    """Cấu hình đầy đủ cho pipeline chẩn đoán & phân vùng hợp nhất hai nhánh."""

    # 1. Tiền xử lý
    use_skull_crop: bool = True
    use_clahe: bool = True
    skull_thresh: int = 45
    skull_iterations: int = 2
    skull_min_area_frac: float = 0.20
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: tuple[int, int] = (8, 8)
    vit_image_size: int = 224
    sam_image_size: int = 1024

    # 2. Nhánh 1: Phân loại ViT-LoRA & Ngắt sớm
    detection_threshold: float = 0.35
    no_tumor_class: int = 0
    class_names: tuple[str, ...] = ("No Tumor", "Glioma", "Meningioma", "Pituitary")

    # 3. Sinh lời nhắc (Auto-Prompt Generator)
    auto_prompt_mode: str = "auto"      # auto | weakly_supervised | box_head | hybrid_box
    prompt_mode: str = "hybrid"         # hybrid | box
    box_padding: float = 0.0            # 0.0 (mặc định xác nhận ở Tuần 4) hoặc 0.08
    use_negative_point: bool = False    # True để giữ cả điểm dương + điểm âm từ AutoPromptGenerator

    # 4. Nhánh 2: Phân vùng MedSAM-LoRA
    mask_threshold: float = 0.50

    # 5. Tối ưu suy luận
    use_fp16: bool = True
    enable_embedding_cache: bool = True
    cache_max_size: int = 64
    cache_on_cpu: bool = False
    merge_lora_weights: bool = False

    # 6. Hậu xử lý hình thái học
    postprocess: PostProcessConfig = field(default_factory=PostProcessConfig)
    vit_interpolation: int = cv2.INTER_AREA
    use_fp16_vit: bool = True


@dataclass
class PipelineResult:
    """Đầu ra hợp nhất của một lượt suy luận end-to-end trên một lát cắt MRI."""

    has_tumor: bool
    early_exit: bool
    tumor_prob: float
    pred_class: int
    pred_label: str
    class_probs: list[float]

    orig_shape: tuple[int, int]
    crop_box: tuple[int, int, int, int]
    crop_fallback: bool

    prompt_mode_used: str | None
    box_1024: np.ndarray | None
    box_orig: np.ndarray | None
    point_coords_1024: np.ndarray | None
    point_coords_orig: np.ndarray | None
    point_labels: np.ndarray | None

    raw_mask_orig: np.ndarray
    final_mask_orig: np.ndarray
    raw_mask_1024: np.ndarray | None = None
    prob_map_orig: np.ndarray | None = None
    cropped_rgb: np.ndarray | None = None
    fused_heatmap_1024: np.ndarray | None = None

    cache_hit: bool = False
    cache_key: str | None = None
    fp16_active: bool = False
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_summary_dict(self) -> dict:
        return {
            "has_tumor": bool(self.has_tumor),
            "early_exit": bool(self.early_exit),
            "tumor_prob": round(float(self.tumor_prob), 6),
            "pred_class": int(self.pred_class),
            "pred_label": str(self.pred_label),
            "class_probs": [round(float(p), 6) for p in self.class_probs],
            "orig_shape": list(self.orig_shape),
            "crop_box": list(self.crop_box),
            "crop_fallback": bool(self.crop_fallback),
            "prompt_mode_used": self.prompt_mode_used,
            "box_orig": [round(float(v), 2) for v in self.box_orig] if self.box_orig is not None else None,
            "raw_mask_pixels": int(self.raw_mask_orig.sum()),
            "final_mask_pixels": int(self.final_mask_orig.sum()),
            "cache_hit": bool(self.cache_hit),
            "fp16_active": bool(self.fp16_active),
            "timings_ms": {k: round(float(v), 3) for k, v in self.timings_ms.items()},
        }


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _hash_image_rgb(image_rgb: np.ndarray) -> str:
    arr = np.ascontiguousarray(image_rgb)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.dtype.str.encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


class BrainTumorCascadedPipeline:
    """Pipeline nối tiếp hai nhánh: Cắt sọ -> ViT-LoRA (Ngắt sớm/Hybrid Prompt) -> MedSAM-LoRA -> Hậu xử lý."""

    def __init__(
        self,
        vit_model: torch.nn.Module,
        medsam_model: MedSamLoRA,
        config: PipelineConfig | None = None,
        device: str | torch.device | None = None,
    ):
        self.config = config or PipelineConfig()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.vit_model = vit_model.to(self.device).eval()
        self.medsam_model = medsam_model.to(self.device).eval()
        sig = inspect.signature(self.vit_model.forward).parameters
        self._vit_supports_return_dict = (
            "return_dict" in sig
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.values())
        )

        if self.config.merge_lora_weights and hasattr(self.medsam_model, "merge_lora_for_inference"):
            self.medsam_model.merge_lora_for_inference()

        self.auto_prompt = AutoPromptGenerator(
            self.vit_model,
            mode=self.config.auto_prompt_mode,
            threshold=self.config.detection_threshold,
            box_padding=self.config.box_padding,
            out_size=(self.config.sam_image_size, self.config.sam_image_size),
            no_tumor_class=self.config.no_tumor_class,
        )
        self.embedding_cache = ImageEmbeddingCache(
            max_size=self.config.cache_max_size if self.config.enable_embedding_cache else 0,
            store_on_cpu=self.config.cache_on_cpu,
        )

    @property
    def fp16_active(self) -> bool:
        return bool(self.config.use_fp16 and self.device.type == "cuda")

    def _autocast_ctx(self):
        if self.fp16_active:
            return torch.amp.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    # ------------------------------------------------------------------ Tiền xử lý ảnh
    def preprocess_image(
        self,
        image: np.ndarray,
        input_color: str = "rgb",
    ) -> tuple[np.ndarray, tuple[int, int, int, int], bool]:
        """Chuẩn hóa về RGB uint8, thực hiện cắt sọ (nếu bật) và cân bằng tương phản CLAHE (nếu bật)."""
        arr = np.asarray(image)
        if arr.ndim == 2:
            rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            code = cv2.COLOR_BGRA2RGB if input_color.lower() == "bgr" else cv2.COLOR_RGBA2RGB
            rgb = cv2.cvtColor(arr, code)
        elif arr.ndim == 3 and arr.shape[2] == 3:
            rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB) if input_color.lower() == "bgr" else arr.copy()
        else:
            raise ValueError(f"Định dạng ảnh không hỗ trợ: shape={arr.shape}")

        if rgb.dtype != np.uint8:
            mx = float(rgb.max()) if rgb.size else 0.0
            rgb = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8) if mx <= 1.0 else np.clip(rgb, 0, 255).astype(np.uint8)

        h, w = rgb.shape[:2]
        if self.config.use_skull_crop:
            bgr_for_crop = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            crop_box, fallback = skull_crop_box(
                bgr_for_crop,
                thresh=self.config.skull_thresh,
                iterations=self.config.skull_iterations,
                min_area_frac=self.config.skull_min_area_frac,
            )
            x0, y0, x1, y1 = crop_box
            cropped = rgb[y0:y1, x0:x1]
        else:
            crop_box = (0, 0, w, h)
            fallback = False
            cropped = rgb

        if self.config.use_clahe:
            cropped = apply_clahe(
                cropped,
                clip_limit=self.config.clahe_clip_limit,
                tile_grid_size=self.config.clahe_tile_grid,
            )
        return cropped, crop_box, fallback

    def _to_vit_tensor(self, rgb: np.ndarray) -> torch.Tensor:
        sz = self.config.vit_image_size
        resized = cv2.resize(rgb, (sz, sz), interpolation=self.config.vit_interpolation).astype(np.float32) / 255.0
        input_norm = getattr(self.vit_model, "input_norm", "imagenet")
        if input_norm == "imagenet":
            mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
            std = np.asarray(IMAGENET_STD, dtype=np.float32)
            normed = (resized - mean) / std
        else:
            normed = (resized - 0.5) / 0.5
        return torch.from_numpy(normed).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def _to_sam_tensor(self, rgb: np.ndarray) -> torch.Tensor:
        sz = self.config.sam_image_size
        resized = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        mn, mx = float(resized.min()), float(resized.max())
        normed = (resized - mn) / max(mx - mn, 1e-8)
        return torch.from_numpy(normed).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def _label_name(self, pred_class: int, num_classes: int) -> str:
        if num_classes == 2:
            return "Tumor" if pred_class == 1 else "No Tumor"
        if 0 <= pred_class < len(self.config.class_names):
            return self.config.class_names[pred_class]
        return f"class_{pred_class}"

    # ------------------------------------------------------------------ Trích & cache Image Embedding
    def _get_or_encode_embedding(
        self,
        sam_tensor: torch.Tensor,
        cache_key: str,
        bypass_cache: bool = False,
    ) -> tuple[torch.Tensor, bool, float]:
        t0 = time.perf_counter()
        if not bypass_cache and self.config.enable_embedding_cache:
            cached = self.embedding_cache.get(cache_key, self.device)
            if cached is not None:
                _sync_cuda(self.device)
                return cached, True, (time.perf_counter() - t0) * 1000.0

        with torch.inference_mode(), self._autocast_ctx():
            embed = self.medsam_model.encode_image(sam_tensor)
        _sync_cuda(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not bypass_cache and self.config.enable_embedding_cache:
            self.embedding_cache.put(cache_key, embed)
        return embed, False, elapsed_ms

    # ------------------------------------------------------------------ Suy luận End-to-End
    def predict(
        self,
        image: np.ndarray,
        input_color: str = "rgb",
        image_key: str | None = None,
        prompt_mode: str | None = None,
        box_padding: float | None = None,
        detection_threshold: float | None = None,
        mask_threshold: float | None = None,
        bypass_cache: bool = False,
        return_prob_map: bool = False,
        return_cropped: bool = False,
        return_heatmap: bool = False,
        prompt_override: dict | None = None,
    ) -> PipelineResult:
        """Chạy toàn bộ pipeline trên 1 lát cắt MRI.

        Thứ tự:
          1. Cắt hộp sọ + CLAHE.
          2. Nhánh 1 (`ViT-LoRA`, FP16): phân loại & tính `P(Tumor)`.
             Nếu `P(Tumor) < threshold` (và không có `prompt_override`) -> **ngắt sớm**, trả về mask rỗng.
          3. Sinh `Hybrid Prompt` (`Box + Peak Point`) qua `ViTDetBoxHead + extract_peak_points`
             hoặc `AutoPromptGenerator (Rollout + LayerCAM)`.
          4. Nhánh 2 (`MedSAM-LoRA`, FP16 + Image Embedding Caching): giải mã mặt nạ phân vùng.
          5. Hậu xử lý hình thái học + ánh xạ ngược về ảnh gốc `(H_orig, W_orig)`.
        """
        t_total_0 = time.perf_counter()
        timings: dict[str, float] = {
            "preprocess": 0.0,
            "stage1_classify": 0.0,
            "prompt_gen": 0.0,
            "stage2_encode": 0.0,
            "stage2_decode": 0.0,
            "postprocess": 0.0,
            "total": 0.0,
        }

        arr_in = np.asarray(image)
        orig_shape = (int(arr_in.shape[0]), int(arr_in.shape[1]))
        tau = self.config.detection_threshold if detection_threshold is None else float(detection_threshold)
        pad = self.config.box_padding if box_padding is None else float(box_padding)
        active_prompt_mode = (prompt_mode or self.config.prompt_mode).lower().strip()
        if active_prompt_mode not in ("hybrid", "box"):
            raise ValueError("prompt_mode phải là 'hybrid' hoặc 'box'")
        m_thr = self.config.mask_threshold if mask_threshold is None else float(mask_threshold)

        # ---- Bước 1: Tiền xử lý (Cắt sọ + CLAHE) ----
        t0 = time.perf_counter()
        cropped_rgb, crop_box, crop_fallback = self.preprocess_image(image, input_color=input_color)
        vit_tensor = self._to_vit_tensor(cropped_rgb)
        cache_key = image_key if image_key is not None else _hash_image_rgb(cropped_rgb)
        timings["preprocess"] = (time.perf_counter() - t0) * 1000.0

        # ---- Bước 2: Nhánh 1 (ViT-LoRA phân loại, FP16) ----
        _sync_cuda(self.device)
        t0 = time.perf_counter()
        vit_autocast = self._autocast_ctx() if self.config.use_fp16_vit else nullcontext()
        with torch.inference_mode(), vit_autocast:
            vit_out = (
                self.vit_model(vit_tensor, return_dict=True)
                if self._vit_supports_return_dict
                else self.vit_model(vit_tensor)
            )
        _sync_cuda(self.device)
        timings["stage1_classify"] = (time.perf_counter() - t0) * 1000.0

        logits = vit_out["logits"] if isinstance(vit_out, dict) else vit_out
        pred_boxes_norm = vit_out.get("pred_boxes") if isinstance(vit_out, dict) else None
        probs = F.softmax(logits.float(), dim=-1)[0]
        num_classes = int(probs.shape[-1])
        tumor_prob = float(probs[1].item()) if num_classes == 2 else float(1.0 - probs[self.config.no_tumor_class].item())
        pred_class = int(probs.argmax().item())
        pred_label = self._label_name(pred_class, num_classes)
        has_tumor = (tumor_prob >= tau) or (prompt_override is not None)

        # ---- Ngắt sớm (Early Exit) khi No Tumor ----
        if not has_tumor:
            empty_orig = np.zeros(orig_shape, dtype=bool)
            timings["total"] = (time.perf_counter() - t_total_0) * 1000.0
            return PipelineResult(
                has_tumor=False,
                early_exit=True,
                tumor_prob=tumor_prob,
                pred_class=pred_class,
                pred_label=pred_label,
                class_probs=[float(v) for v in probs.detach().cpu().tolist()],
                orig_shape=orig_shape,
                crop_box=crop_box,
                crop_fallback=crop_fallback,
                prompt_mode_used=None,
                box_1024=None,
                box_orig=None,
                point_coords_1024=None,
                point_coords_orig=None,
                point_labels=None,
                raw_mask_orig=empty_orig,
                final_mask_orig=empty_orig.copy(),
                prob_map_orig=np.zeros(orig_shape, dtype=np.float32) if return_prob_map else None,
                cropped_rgb=cropped_rgb if return_cropped else None,
                cache_hit=False,
                cache_key=cache_key,
                fp16_active=self.fp16_active,
                timings_ms=timings,
            )

        # ---- Bước 3: Tự sinh Hybrid Prompt (hoặc dùng prompt_override) ----
        sam_tensor = self._to_sam_tensor(cropped_rgb)
        sam_sz = self.config.sam_image_size
        fused_hm_np = None

        _sync_cuda(self.device)
        t0 = time.perf_counter()
        if prompt_override is not None:
            box_1024_t = torch.as_tensor(prompt_override["box_1024"], dtype=torch.float32, device=self.device).reshape(1, 4)
            if prompt_override.get("point_coords_1024") is not None and prompt_override.get("point_labels") is not None:
                pt_coords_t = torch.as_tensor(
                    prompt_override["point_coords_1024"], dtype=torch.float32, device=self.device
                ).reshape(1, -1, 2)
                pt_labels_t = torch.as_tensor(
                    prompt_override["point_labels"], dtype=torch.long, device=self.device
                ).reshape(1, -1)
            else:
                pt_coords_t, pt_labels_t = None, None
        else:
            use_fast_box_head = (
                pred_boxes_norm is not None
                and self.config.auto_prompt_mode in ("auto", "box_head")
                and not return_heatmap
                and not self.config.use_negative_point
            )
            if use_fast_box_head:
                padded_norm = pad_normalized_boxes(pred_boxes_norm.float(), padding_ratio=pad)
                box_1024_t = padded_norm * float(sam_sz)
                if active_prompt_mode == "hybrid":
                    pt_coords_t, pt_labels_t = extract_peak_points(sam_tensor, box_1024_t)
                else:
                    pt_coords_t, pt_labels_t = None, None
            else:
                # Cơ chế 1 (Attention Rollout + LayerCAM) hoặc khi cần bản đồ nhiệt / điểm âm
                ap_out = self.auto_prompt.generate(
                    vit_tensor,
                    mode=self.config.auto_prompt_mode,
                    threshold=tau,
                    box_padding=pad,
                )
                box_1024_t = ap_out["boxes_1024"].to(self.device, dtype=torch.float32)
                if return_heatmap:
                    fused_hm_np = ap_out["fused_heatmap"][0].detach().cpu().numpy()
                if active_prompt_mode == "hybrid":
                    if self.config.use_negative_point:
                        pt_coords_t = ap_out["point_coords_1024"].to(self.device, dtype=torch.float32)
                        pt_labels_t = ap_out["point_labels"].to(self.device, dtype=torch.long)
                    else:
                        pt_coords_t = ap_out["peak_points_1024"].to(self.device, dtype=torch.float32).unsqueeze(1)
                        pt_labels_t = torch.ones((1, 1), dtype=torch.long, device=self.device)
                else:
                    pt_coords_t, pt_labels_t = None, None

        _sync_cuda(self.device)
        timings["prompt_gen"] = (time.perf_counter() - t0) * 1000.0

        # ---- Bước 4: Nhánh 2 (MedSAM-LoRA với FP16 + Image Embedding Caching) ----
        embed, cache_hit, encode_ms = self._get_or_encode_embedding(
            sam_tensor, cache_key=cache_key, bypass_cache=bypass_cache
        )
        timings["stage2_encode"] = encode_ms

        _sync_cuda(self.device)
        t0 = time.perf_counter()
        points_arg = (pt_coords_t, pt_labels_t) if (active_prompt_mode == "hybrid" and pt_coords_t is not None) else None
        with torch.inference_mode(), self._autocast_ctx():
            logits_1024 = self.medsam_model.decode_with_embedding(
                embed,
                box_1024_t,
                points=points_arg,
                out_size=(sam_sz, sam_sz),
                upsample=True,
            )
            probs_1024 = torch.sigmoid(logits_1024.float())[0, 0]
        _sync_cuda(self.device)
        timings["stage2_decode"] = (time.perf_counter() - t0) * 1000.0

        probs_1024_np = probs_1024.detach().cpu().numpy()
        raw_mask_1024 = probs_1024_np > m_thr

        # ---- Bước 5: Hậu xử lý hình thái học + Ánh xạ ngược về ảnh gốc ----
        t0 = time.perf_counter()
        box_1024_np = box_1024_t[0].detach().cpu().numpy().astype(np.float32)
        post_mask_1024 = morphological_postprocess(
            raw_mask_1024,
            config=self.config.postprocess,
            prompt_box=box_1024_np,
        )
        raw_mask_orig = map_mask_to_original(raw_mask_1024, crop_box, orig_shape)
        final_mask_orig = map_mask_to_original(post_mask_1024, crop_box, orig_shape)
        prob_map_orig = map_prob_to_original(probs_1024_np, crop_box, orig_shape) if return_prob_map else None

        box_orig_np = map_box_to_original(box_1024_np, crop_box, src_size=(sam_sz, sam_sz))
        pt_coords_1024_np = pt_coords_t[0].detach().cpu().numpy().astype(np.float32) if points_arg is not None else None
        pt_coords_orig_np = (
            map_points_to_original(pt_coords_1024_np, crop_box, src_size=(sam_sz, sam_sz))
            if pt_coords_1024_np is not None
            else None
        )
        pt_labels_np = pt_labels_t[0].detach().cpu().numpy().astype(np.int64) if points_arg is not None else None
        timings["postprocess"] = (time.perf_counter() - t0) * 1000.0
        timings["total"] = (time.perf_counter() - t_total_0) * 1000.0

        return PipelineResult(
            has_tumor=True,
            early_exit=False,
            tumor_prob=tumor_prob,
            pred_class=pred_class,
            pred_label=pred_label,
            class_probs=[float(v) for v in probs.detach().cpu().tolist()],
            orig_shape=orig_shape,
            crop_box=crop_box,
            crop_fallback=crop_fallback,
            prompt_mode_used=active_prompt_mode,
            box_1024=box_1024_np,
            box_orig=box_orig_np,
            point_coords_1024=pt_coords_1024_np,
            point_coords_orig=pt_coords_orig_np,
            point_labels=pt_labels_np,
            raw_mask_orig=raw_mask_orig,
            final_mask_orig=final_mask_orig,
            raw_mask_1024=raw_mask_1024,
            prob_map_orig=prob_map_orig,
            cropped_rgb=cropped_rgb if return_cropped else None,
            fused_heatmap_1024=fused_hm_np,
            cache_hit=cache_hit,
            cache_key=cache_key,
            fp16_active=self.fp16_active,
            timings_ms=timings,
        )

    def resegment_with_prompt(
        self,
        image: np.ndarray,
        box_orig: list[float] | np.ndarray,
        point_coords_orig: list[list[float]] | np.ndarray | None = None,
        point_labels: list[int] | np.ndarray | None = None,
        input_color: str = "rgb",
        image_key: str | None = None,
        mask_threshold: float | None = None,
        return_prob_map: bool = False,
    ) -> PipelineResult:
        """Tái phân vùng trên cùng ảnh MRI với lời nhắc tùy chỉnh, tận dụng Image Embedding Cache."""
        cropped_rgb, crop_box, _ = self.preprocess_image(image, input_color=input_color)
        x0_c, y0_c, x1_c, y1_c = [float(v) for v in crop_box]
        cw, ch = max(1.0, x1_c - x0_c), max(1.0, y1_c - y0_c)
        sz = float(self.config.sam_image_size)

        bo = np.asarray(box_orig, dtype=np.float32).reshape(4)
        box_1024 = np.array(
            [
                np.clip((bo[0] - x0_c) * (sz / cw), 0.0, sz),
                np.clip((bo[1] - y0_c) * (sz / ch), 0.0, sz),
                np.clip((bo[2] - x0_c) * (sz / cw), 0.0, sz),
                np.clip((bo[3] - y0_c) * (sz / ch), 0.0, sz),
            ],
            dtype=np.float32,
        )

        override: dict = {"box_1024": box_1024}
        use_mode = "box"
        if point_coords_orig is not None and point_labels is not None:
            pts = np.asarray(point_coords_orig, dtype=np.float32).reshape(-1, 2).copy()
            pts[:, 0] = np.clip((pts[:, 0] - x0_c) * (sz / cw), 0.0, sz)
            pts[:, 1] = np.clip((pts[:, 1] - y0_c) * (sz / ch), 0.0, sz)
            override["point_coords_1024"] = pts
            override["point_labels"] = np.asarray(point_labels, dtype=np.int64).reshape(-1)
            use_mode = "hybrid"

        key = image_key if image_key is not None else _hash_image_rgb(cropped_rgb)
        return self.predict(
            image,
            input_color=input_color,
            image_key=key,
            prompt_mode=use_mode,
            mask_threshold=mask_threshold,
            return_prob_map=return_prob_map,
            prompt_override=override,
        )

    # ------------------------------------------------------------------ Nạp từ checkpoint thực
    @classmethod
    def from_checkpoints(
        cls,
        vit_ckpt: str | Path,
        medsam_base_ckpt: str | Path,
        medsam_lora_ckpt: str | Path | None = None,
        num_classes: int = 4,
        vit_lora_r: int = 8,
        vit_lora_alpha: int = 16,
        use_box_head: bool = True,
        medsam_lora_r: int = 8,
        medsam_lora_alpha: float = 16.0,
        config: PipelineConfig | None = None,
        device: str | torch.device | None = None,
        verify_medsam_md5: bool = True,
    ) -> "BrainTumorCascadedPipeline":
        """Khởi tạo pipeline hoàn chỉnh từ checkpoint ViT-LoRA (Tuần 3) và MedSAM-LoRA (Tuần 4)."""
        dev = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        vit_state = torch.load(Path(vit_ckpt), map_location="cpu", weights_only=False)
        if isinstance(vit_state, dict):
            sd = vit_state.get("model_state_dict") or vit_state.get("state_dict") or vit_state
            cfg_meta = vit_state.get("config") or {}
        else:
            sd, cfg_meta = vit_state, {}

        inferred_num_classes = int(cfg_meta.get("num_classes") or (2 if cfg_meta.get("task") == "binary" else num_classes))
        inferred_r = int(cfg_meta.get("lora_r", vit_lora_r))
        inferred_alpha = int(cfg_meta.get("lora_alpha", vit_lora_alpha))
        inferred_box_head = any(k.startswith("box_head.") for k in sd.keys())
        vit_model = ViTLoRA(
            num_classes=inferred_num_classes,
            lora_r=inferred_r,
            lora_alpha=inferred_alpha,
            use_box_head=use_box_head and inferred_box_head,
            pretrained=True,
        )
        model_keys = set(vit_model.state_dict().keys())
        if not any(k in model_keys for k in sd if "lora_" in k):
            # Hỗ trợ chuyển đổi tên lớp Attention giữa transformers 4.x (query/value) và 5.x (q_proj/v_proj)
            remapped = {}
            for k, v in sd.items():
                nk = k.replace(".attention.query.", ".attention.q_proj.").replace(".attention.value.", ".attention.v_proj.")
                if nk not in model_keys:
                    nk = k.replace(".attention.q_proj.", ".attention.query.").replace(".attention.v_proj.", ".attention.value.")
                remapped[nk] = v
            sd = remapped
        vit_model.load_state_dict(sd, strict=False)

        medsam_model = MedSamLoRA.from_checkpoint(
            medsam_base_ckpt,
            lora_r=medsam_lora_r,
            lora_alpha=medsam_lora_alpha,
            device=dev,
            verify=verify_medsam_md5,
        )
        if medsam_lora_ckpt is not None:
            medsam_ck = torch.load(Path(medsam_lora_ckpt), map_location="cpu", weights_only=False)
            if isinstance(medsam_ck, dict):
                msd = (
                    medsam_ck.get("state_dict")
                    or medsam_ck.get("best_state")
                    or medsam_ck.get("model_state_dict")
                    or medsam_ck.get("model_state")
                    or medsam_ck
                )
            else:
                msd = medsam_ck
            medsam_model.load_state_dict(msd, strict=False)

        return cls(vit_model=vit_model, medsam_model=medsam_model, config=config, device=dev)
