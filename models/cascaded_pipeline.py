"""Pipeline hợp nhất hai nhánh (Tuần 5): Cắt sọ -> ViT-LoRA (Ngắt sớm / Hybrid Prompt) -> MedSAM-LoRA -> Hậu xử lý.

Tối ưu suy luận:
  * FP16 (`torch.amp.autocast("cuda", dtype=torch.float16)`) khi chạy trên GPU CUDA.
  * Image Embedding Caching (LRU cache theo SHA-256 ảnh): tái sử dụng trực tiếp embedding `(1, 256, 64, 64)`
    của Image Encoder khi thay đổi lời nhắc, ngưỡng hoặc tái phân vùng trên cùng lát cắt MRI.
  * Early Exit (Ngắt sớm): bỏ qua hoàn toàn Auto-Prompt, MedSAM-LoRA và hậu xử lý khi `P(Tumor) < threshold`.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import hashlib
import inspect
from pathlib import Path
import threading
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


def _same_torch_device(a: torch.device, b: torch.device) -> bool:
    if a.type != b.type:
        return False
    if a.type == "cuda":
        ai = 0 if a.index is None else a.index
        bi = 0 if b.index is None else b.index
        return ai == bi
    return True


class ImageEmbeddingCache:
    """Bộ nhớ đệm LRU an toàn đa luồng lưu `image_embeddings` của MedSAM Image Encoder theo khóa băm ảnh."""

    def __init__(self, max_size: int = 64, store_on_cpu: bool = False):
        if max_size < 0:
            raise ValueError("max_size phải >= 0")
        self.max_size = int(max_size)
        self.store_on_cpu = bool(store_on_cpu)
        self._store: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str, device: torch.device | str) -> torch.Tensor | None:
        target = torch.device(device)
        with self._lock:
            if self.max_size == 0 or key not in self._store:
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            emb = self._store[key]
            if _same_torch_device(emb.device, target):
                return emb.clone()
            return emb.to(target, non_blocking=True)

    def put(self, key: str, embedding: torch.Tensor) -> None:
        with self._lock:
            if self.max_size == 0:
                return
            if self.store_on_cpu:
                val = embedding.detach().cpu()
                if torch.cuda.is_available():
                    try:
                        val = val.pin_memory()
                    except RuntimeError:
                        pass
            else:
                val = embedding.detach().clone()
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = val
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def invalidate(self, key: str) -> bool:
        with self._lock:
            return self._store.pop(key, None) is not None

    def set_max_size(self, max_size: int) -> int:
        """Thay đổi sức chứa LRU cache an toàn đa luồng và cắt bớt mục cũ nếu thu nhỏ."""
        if max_size < 0:
            raise ValueError("max_size phải >= 0")
        with self._lock:
            self.max_size = int(max_size)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)
            return self.max_size

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self.hits = 0
            self.misses = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    def stats(self) -> dict:
        with self._lock:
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
    """Cấu hình đầy đủ cho pipeline hỗ trợ sàng lọc & phân vùng hợp nhất hai nhánh."""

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

    # 6. Hậu xử lý hình thái học & tương thích tiền xử lý
    postprocess: PostProcessConfig = field(default_factory=PostProcessConfig)
    vit_interpolation: int = cv2.INTER_AREA
    sam_interpolation: int = cv2.INTER_CUBIC
    sam_norm_mode: str = "minmax"       # minmax | div255
    use_fp16_vit: bool = True
    profile_timings: bool = False       # Bật True khi đo benchmark CUDA chính xác từng bước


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

    def raw_mask_pixels(self) -> int:
        return int(self.raw_mask_orig.sum())

    def final_mask_pixels(self) -> int:
        return int(self.final_mask_orig.sum())

    def has_raw_mask(self) -> bool:
        return bool(self.raw_mask_orig.any())

    def has_final_mask(self) -> bool:
        return bool(self.final_mask_orig.any())

    def timing_ms(self, stage: str = "total", default: float = 0.0) -> float:
        return float(self.timings_ms.get(stage, default))

    def timing_breakdown(self) -> dict[str, float]:
        return {str(k): float(v) for k, v in self.timings_ms.items()}

    def primary_point_orig(self) -> tuple[float, float] | None:
        if self.point_coords_orig is None or len(self.point_coords_orig) == 0:
            return None
        pt = self.point_coords_orig[0]
        return float(pt[0]), float(pt[1])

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


def _sync_cuda(device: torch.device, enabled: bool = False) -> None:
    if enabled and device.type == "cuda":
        torch.cuda.synchronize(device)


def _hash_image_rgb(image_rgb: np.ndarray) -> str:
    arr = np.ascontiguousarray(image_rgb)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.dtype.str.encode("ascii"))
    h.update(memoryview(arr))
    return h.hexdigest()


def _to_uint8_safe(arr: np.ndarray) -> np.ndarray:
    """Chuyển an toàn mọi kiểu dữ liệu ảnh (float32/float64/uint16/int16) về uint8 trước khi gọi OpenCV."""
    if arr.dtype == np.uint8:
        return arr
    f = arr.astype(np.float32, copy=False)
    if f.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    finite = np.isfinite(f)
    if not finite.any():
        raise ValueError("Ảnh đầu vào chỉ gồm giá trị không hữu hạn (NaN/Inf).")
    if not finite.all():
        med = float(np.median(f[finite]))
        f = np.where(finite, f, med).astype(np.float32)
    mn, mx = float(f.min()), float(f.max())
    if np.issubdtype(arr.dtype, np.floating) and mn >= 0.0 and mx <= 1.0:
        return np.clip(f * 255.0, 0.0, 255.0).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating) and mn >= 0.0 and mx <= 255.0:
        return np.clip(f, 0.0, 255.0).astype(np.uint8)
    # Ảnh y tế 12/16-bit (DICOM/NIfTI) hoặc dải tùy ý -> chuẩn hóa min-max bảo toàn tương phản
    if mx > mn:
        return np.clip((f - mn) / (mx - mn) * 255.0, 0.0, 255.0).astype(np.uint8)
    return np.zeros(arr.shape, dtype=np.uint8)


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
        self._infer_lock = threading.RLock()

    @property
    def fp16_active(self) -> bool:
        return bool(self.config.use_fp16 and self.device.type == "cuda")

    @property
    def detection_threshold(self) -> float:
        return float(self.config.detection_threshold)

    def clear_cache(self) -> None:
        with self._infer_lock:
            self.embedding_cache.clear()

    def cache_stats(self) -> dict:
        with self._infer_lock:
            return self.embedding_cache.stats()

    def param_profile(self) -> dict[str, dict]:
        """Trả thống kê tham số của cả hai nhánh ViT-LoRA và MedSAM-LoRA."""
        return {
            "vit": dict(self.vit_model.param_counts()),
            "medsam": dict(self.medsam_model.param_counts()),
        }

    def is_lora_merged(self) -> bool:
        return any(getattr(m, "merged", False) for m in self.medsam_model.modules())

    def set_lora_merged(self, merged: bool) -> None:
        with self._infer_lock:
            if merged and hasattr(self.medsam_model, "merge_lora_for_inference"):
                self.medsam_model.merge_lora_for_inference()
            elif not merged and hasattr(self.medsam_model, "unmerge_lora"):
                self.medsam_model.unmerge_lora()

    @contextmanager
    def runtime_options(
        self,
        *,
        use_skull_crop: bool | None = None,
        use_clahe: bool | None = None,
        use_fp16: bool | None = None,
        enable_embedding_cache: bool | None = None,
        cache_max_size: int | None = None,
        profile_timings: bool | None = None,
        detection_threshold: float | None = None,
        clear_cache_on_enter: bool = False,
        clear_cache_on_exit: bool = False,
    ):
        """Ghi đè tạm thời cấu hình suy luận/cache dưới khóa tái nhập và tự khôi phục khi thoát."""
        with self._infer_lock:
            orig = (
                self.config.use_skull_crop,
                self.config.use_clahe,
                self.config.use_fp16,
                self.config.enable_embedding_cache,
                self.config.profile_timings,
                self.config.detection_threshold,
                self.embedding_cache.max_size,
            )
            try:
                if use_skull_crop is not None:
                    self.config.use_skull_crop = bool(use_skull_crop)
                if use_clahe is not None:
                    self.config.use_clahe = bool(use_clahe)
                if use_fp16 is not None:
                    self.config.use_fp16 = bool(use_fp16)
                if enable_embedding_cache is not None:
                    self.config.enable_embedding_cache = bool(enable_embedding_cache)
                if cache_max_size is not None:
                    self.embedding_cache.set_max_size(int(cache_max_size))
                if profile_timings is not None:
                    self.config.profile_timings = bool(profile_timings)
                if detection_threshold is not None:
                    self.config.detection_threshold = float(detection_threshold)
                if clear_cache_on_enter:
                    self.embedding_cache.clear()
                yield self
            finally:
                if clear_cache_on_exit:
                    self.embedding_cache.clear()
                (
                    self.config.use_skull_crop,
                    self.config.use_clahe,
                    self.config.use_fp16,
                    self.config.enable_embedding_cache,
                    self.config.profile_timings,
                    self.config.detection_threshold,
                    orig_max_size,
                ) = orig
                self.embedding_cache.set_max_size(orig_max_size)

    @contextmanager
    def pure_fp16_mode(self):
        """Tạm chuyển toàn bộ trọng số sang Pure FP16 (.half()) và khôi phục nguyên vẹn FP32 khi thoát."""
        with self._infer_lock:
            vit_sd_bak = {k: v.detach().cpu().clone() for k, v in self.vit_model.state_dict().items()}
            sam_sd_bak = {k: v.detach().cpu().clone() for k, v in self.medsam_model.state_dict().items()}
            try:
                self.vit_model.half()
                self.medsam_model.half()
                yield self
            finally:
                self.vit_model.float()
                self.vit_model.load_state_dict(vit_sd_bak, strict=True)
                self.vit_model.to(self.device).eval()
                self.medsam_model.float()
                self.medsam_model.load_state_dict(sam_sd_bak, strict=True)
                self.medsam_model.to(self.device).eval()
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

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
        """Chuẩn hóa an toàn về RGB uint8 (hỗ trợ cả uint16/int16/float64), cắt sọ và CLAHE (nếu bật)."""
        arr = np.asarray(image)
        if arr.ndim not in (2, 3):
            raise ValueError(f"Định dạng ảnh không hỗ trợ: shape={arr.shape}")
        arr_u8 = _to_uint8_safe(arr)
        if arr_u8.ndim == 2:
            rgb = cv2.cvtColor(arr_u8, cv2.COLOR_GRAY2RGB)
        elif arr_u8.shape[2] == 1:
            rgb = cv2.cvtColor(arr_u8[:, :, 0], cv2.COLOR_GRAY2RGB)
        elif arr_u8.shape[2] == 4:
            code = cv2.COLOR_BGRA2RGB if input_color.lower() == "bgr" else cv2.COLOR_RGBA2RGB
            rgb = cv2.cvtColor(arr_u8, code)
        elif arr_u8.shape[2] == 3:
            rgb = cv2.cvtColor(arr_u8, cv2.COLOR_BGR2RGB) if input_color.lower() == "bgr" else arr_u8.copy()
        else:
            raise ValueError(f"Định dạng ảnh không hỗ trợ: shape={arr.shape}")

        h, w = rgb.shape[:2]
        if self.config.use_skull_crop:
            bgr_for_crop = (
                arr_u8 if (arr_u8.ndim == 3 and arr_u8.shape[2] == 3 and input_color.lower() == "bgr")
                else cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            )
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
        resized = cv2.resize(rgb, (sz, sz), interpolation=self.config.sam_interpolation).astype(np.float32)
        if self.config.sam_norm_mode == "div255":
            normed = resized / 255.0
        else:
            mn, mx = float(resized.min()), float(resized.max())
            normed = (resized - mn) / max(mx - mn, 1e-8)
        return torch.from_numpy(normed).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def _compose_cache_key(self, base_key: str) -> str:
        return (
            f"{base_key}|sz={self.config.sam_image_size}|fp16={int(self.fp16_active)}"
            f"|norm={self.config.sam_norm_mode}|interp={self.config.sam_interpolation}"
            f"|crop={int(self.config.use_skull_crop)}|clahe={int(self.config.use_clahe)}"
        )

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
        full_key = self._compose_cache_key(cache_key)
        sync = bool(self.config.profile_timings)
        if not bypass_cache and self.config.enable_embedding_cache:
            cached = self.embedding_cache.get(full_key, self.device)
            if cached is not None:
                _sync_cuda(self.device, sync)
                return cached, True, (time.perf_counter() - t0) * 1000.0

        with torch.inference_mode(), self._autocast_ctx():
            embed = self.medsam_model.encode_image(sam_tensor)
        _sync_cuda(self.device, sync)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not bypass_cache and self.config.enable_embedding_cache:
            self.embedding_cache.put(full_key, embed)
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
        if arr_in.ndim not in (2, 3):
            raise ValueError(f"Định dạng ảnh không hỗ trợ: shape={arr_in.shape}")
        orig_shape = (int(arr_in.shape[0]), int(arr_in.shape[1]))
        sync = bool(self.config.profile_timings)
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
        with self._infer_lock:
            _sync_cuda(self.device, sync)
            t0 = time.perf_counter()
            vit_autocast = self._autocast_ctx() if self.config.use_fp16_vit else nullcontext()
            with torch.inference_mode(), vit_autocast:
                vit_out = (
                    self.vit_model(vit_tensor, return_dict=True)
                    if self._vit_supports_return_dict
                    else self.vit_model(vit_tensor)
                )
            _sync_cuda(self.device, sync)
            timings["stage1_classify"] = (time.perf_counter() - t0) * 1000.0

            logits = vit_out["logits"] if isinstance(vit_out, dict) else vit_out
            pred_boxes_norm = vit_out.get("pred_boxes") if isinstance(vit_out, dict) else None
            probs = F.softmax(logits.float(), dim=-1)[0]
            num_classes = int(probs.shape[-1])
            tumor_prob = float(1.0 - probs[self.config.no_tumor_class].item())
            pred_class = int(probs.argmax().item())
            has_tumor = (tumor_prob >= tau) or (prompt_override is not None)
            if has_tumor and pred_class == self.config.no_tumor_class and num_classes > 1:
                tumor_probs_only = probs.clone()
                tumor_probs_only[self.config.no_tumor_class] = -1.0
                subtype_idx = int(tumor_probs_only.argmax().item())
                pred_label = self._label_name(subtype_idx, num_classes)
            else:
                pred_label = self._label_name(pred_class, num_classes)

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

            _sync_cuda(self.device, sync)
            t0 = time.perf_counter()
            override_has_points = False
            if prompt_override is not None:
                if "box_1024" not in prompt_override or prompt_override["box_1024"] is None:
                    raise ValueError("prompt_override bắt buộc phải cung cấp khóa 'box_1024' hợp lệ (4 phần tử).")
                raw_b = torch.as_tensor(prompt_override["box_1024"], dtype=torch.float32, device=self.device).reshape(4)
                bx0 = torch.minimum(raw_b[0], raw_b[2]).clamp(0.0, float(sam_sz))
                by0 = torch.minimum(raw_b[1], raw_b[3]).clamp(0.0, float(sam_sz))
                bx1 = torch.maximum(raw_b[0], raw_b[2]).clamp(0.0, float(sam_sz))
                by1 = torch.maximum(raw_b[1], raw_b[3]).clamp(0.0, float(sam_sz))
                box_1024_t = torch.stack([bx0, by0, bx1, by1]).unsqueeze(0)
                if prompt_override.get("point_coords_1024") is not None and prompt_override.get("point_labels") is not None:
                    pts_arr = np.asarray(prompt_override["point_coords_1024"], dtype=np.float32)
                    lbl_arr = np.asarray(prompt_override["point_labels"], dtype=np.int64).reshape(-1)
                    if pts_arr.size == 0 and lbl_arr.size == 0:
                        pt_coords_t, pt_labels_t = None, None
                    else:
                        if pts_arr.size % 2 != 0:
                            raise ValueError(f"point_coords_1024 không hợp lệ: shape={pts_arr.shape}")
                        pts_2d = pts_arr.reshape(-1, 2)
                        if pts_2d.shape[0] != lbl_arr.shape[0]:
                            raise ValueError(
                                f"Số lượng point_coords_1024 ({pts_2d.shape[0]}) != point_labels ({lbl_arr.shape[0]})."
                            )
                        pt_coords_t = torch.as_tensor(pts_2d, dtype=torch.float32, device=self.device).unsqueeze(0).clamp(0.0, float(sam_sz))
                        pt_labels_t = torch.as_tensor(lbl_arr, dtype=torch.long, device=self.device).unsqueeze(0)
                        override_has_points = True
                        active_prompt_mode = "hybrid"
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

            _sync_cuda(self.device, sync)
            timings["prompt_gen"] = (time.perf_counter() - t0) * 1000.0

            # ---- Bước 4: Nhánh 2 (MedSAM-LoRA với FP16 + Image Embedding Caching) ----
            embed, cache_hit, encode_ms = self._get_or_encode_embedding(
                sam_tensor, cache_key=cache_key, bypass_cache=bypass_cache
            )
            timings["stage2_encode"] = encode_ms

            _sync_cuda(self.device, sync)
            t0 = time.perf_counter()
            points_arg = (
                (pt_coords_t, pt_labels_t)
                if (pt_coords_t is not None and (active_prompt_mode == "hybrid" or override_has_points))
                else None
            )
            with torch.inference_mode(), self._autocast_ctx():
                logits_1024 = self.medsam_model.decode_with_embedding(
                    embed,
                    box_1024_t,
                    points=points_arg,
                    out_size=(sam_sz, sam_sz),
                    upsample=True,
                )
                probs_1024 = torch.sigmoid(logits_1024.float())[0, 0]
            _sync_cuda(self.device, sync)
            timings["stage2_decode"] = (time.perf_counter() - t0) * 1000.0

            probs_1024_np = probs_1024.detach().cpu().numpy()
            box_1024_np = box_1024_t[0].detach().cpu().numpy().astype(np.float32)
            pt_coords_1024_np = pt_coords_t[0].detach().cpu().numpy().astype(np.float32) if points_arg is not None else None
            pt_labels_np = pt_labels_t[0].detach().cpu().numpy().astype(np.int64) if points_arg is not None else None
            class_probs_list = [float(v) for v in probs.detach().cpu().tolist()]

        raw_mask_1024 = probs_1024_np > m_thr

        # ---- Bước 5: Hậu xử lý hình thái học + Ánh xạ ngược về ảnh gốc ----
        t0 = time.perf_counter()
        post_mask_1024 = morphological_postprocess(
            raw_mask_1024,
            config=self.config.postprocess,
            prompt_box=box_1024_np,
        )
        raw_mask_orig = map_mask_to_original(raw_mask_1024, crop_box, orig_shape)
        final_mask_orig = map_mask_to_original(post_mask_1024, crop_box, orig_shape)
        prob_map_orig = map_prob_to_original(probs_1024_np, crop_box, orig_shape) if return_prob_map else None

        box_orig_np = map_box_to_original(box_1024_np, crop_box, src_size=(sam_sz, sam_sz))
        pt_coords_orig_np = (
            map_points_to_original(pt_coords_1024_np, crop_box, src_size=(sam_sz, sam_sz))
            if pt_coords_1024_np is not None
            else None
        )
        timings["postprocess"] = (time.perf_counter() - t0) * 1000.0
        timings["total"] = (time.perf_counter() - t_total_0) * 1000.0

        return PipelineResult(
            has_tumor=True,
            early_exit=False,
            tumor_prob=tumor_prob,
            pred_class=pred_class,
            pred_label=pred_label,
            class_probs=class_probs_list,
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
        """Tái phân vùng trực tiếp với lời nhắc tùy chỉnh (bỏ qua Stage 1 & cắt sọ lặp, tận dụng Image Embedding Cache)."""
        t_total_0 = time.perf_counter()
        arr_in = np.asarray(image)
        if arr_in.ndim not in (2, 3):
            raise ValueError(f"Định dạng ảnh không hỗ trợ: shape={arr_in.shape}")
        orig_shape = (int(arr_in.shape[0]), int(arr_in.shape[1]))
        sync = bool(self.config.profile_timings)
        m_thr = self.config.mask_threshold if mask_threshold is None else float(mask_threshold)

        t0 = time.perf_counter()
        cropped_rgb, crop_box, crop_fallback = self.preprocess_image(image, input_color=input_color)
        pre_ms = (time.perf_counter() - t0) * 1000.0

        x0_c, y0_c, x1_c, y1_c = [float(v) for v in crop_box]
        cw, ch = max(1.0, x1_c - x0_c), max(1.0, y1_c - y0_c)
        sam_sz = self.config.sam_image_size
        sz = float(sam_sz)

        bo = np.asarray(box_orig, dtype=np.float32).reshape(4)
        bx0 = float(np.clip((min(bo[0], bo[2]) - x0_c) * (sz / cw), 0.0, sz))
        by0 = float(np.clip((min(bo[1], bo[3]) - y0_c) * (sz / ch), 0.0, sz))
        bx1 = float(np.clip((max(bo[0], bo[2]) - x0_c) * (sz / cw), 0.0, sz))
        by1 = float(np.clip((max(bo[1], bo[3]) - y0_c) * (sz / ch), 0.0, sz))
        box_1024_np = np.array([bx0, by0, bx1, by1], dtype=np.float32)
        box_1024_t = torch.from_numpy(box_1024_np).to(self.device).unsqueeze(0)

        use_mode = "box"
        pt_coords_t = pt_labels_t = None
        if point_coords_orig is not None and point_labels is not None:
            pts_raw = np.asarray(point_coords_orig, dtype=np.float32)
            lbl_raw = np.asarray(point_labels, dtype=np.int64).reshape(-1)
            if pts_raw.size == 0 and lbl_raw.size == 0:
                pass
            else:
                if pts_raw.size % 2 != 0:
                    raise ValueError(f"point_coords_orig không hợp lệ: shape={pts_raw.shape}")
                pts = pts_raw.reshape(-1, 2).copy()
                if pts.shape[0] != lbl_raw.shape[0]:
                    raise ValueError(
                        f"Số lượng point_coords_orig ({pts.shape[0]}) != point_labels ({lbl_raw.shape[0]})."
                    )
                pts[:, 0] = np.clip((pts[:, 0] - x0_c) * (sz / cw), 0.0, sz)
                pts[:, 1] = np.clip((pts[:, 1] - y0_c) * (sz / ch), 0.0, sz)
                pt_coords_t = torch.from_numpy(pts).to(self.device).unsqueeze(0)
                pt_labels_t = torch.as_tensor(lbl_raw, dtype=torch.long, device=self.device).unsqueeze(0)
                use_mode = "hybrid"

        key = image_key if image_key is not None else _hash_image_rgb(cropped_rgb)
        sam_tensor = self._to_sam_tensor(cropped_rgb)
        with self._infer_lock:
            embed, cache_hit, encode_ms = self._get_or_encode_embedding(sam_tensor, cache_key=key, bypass_cache=False)

            _sync_cuda(self.device, sync)
            t0 = time.perf_counter()
            points_arg = (pt_coords_t, pt_labels_t) if (use_mode == "hybrid" and pt_coords_t is not None) else None
            with torch.inference_mode(), self._autocast_ctx():
                logits_1024 = self.medsam_model.decode_with_embedding(
                    embed, box_1024_t, points=points_arg, out_size=(sam_sz, sam_sz), upsample=True
                )
                probs_1024 = torch.sigmoid(logits_1024.float())[0, 0]
            _sync_cuda(self.device, sync)
            decode_ms = (time.perf_counter() - t0) * 1000.0

            probs_1024_np = probs_1024.detach().cpu().numpy()
            pt_coords_1024_np = pt_coords_t[0].detach().cpu().numpy().astype(np.float32) if points_arg is not None else None
            pt_labels_np = pt_labels_t[0].detach().cpu().numpy().astype(np.int64) if points_arg is not None else None

        raw_mask_1024 = probs_1024_np > m_thr

        t0 = time.perf_counter()
        post_mask_1024 = morphological_postprocess(raw_mask_1024, config=self.config.postprocess, prompt_box=box_1024_np)
        raw_mask_orig = map_mask_to_original(raw_mask_1024, crop_box, orig_shape)
        final_mask_orig = map_mask_to_original(post_mask_1024, crop_box, orig_shape)
        prob_map_orig = map_prob_to_original(probs_1024_np, crop_box, orig_shape) if return_prob_map else None
        box_orig_np = map_box_to_original(box_1024_np, crop_box, src_size=(sam_sz, sam_sz))
        pt_coords_orig_np = (
            map_points_to_original(pt_coords_1024_np, crop_box, src_size=(sam_sz, sam_sz))
            if pt_coords_1024_np is not None
            else None
        )
        post_ms = (time.perf_counter() - t0) * 1000.0

        return PipelineResult(
            has_tumor=True,
            early_exit=False,
            tumor_prob=1.0,
            pred_class=1,
            pred_label="Override Prompt",
            class_probs=[],
            orig_shape=orig_shape,
            crop_box=crop_box,
            crop_fallback=crop_fallback,
            prompt_mode_used=use_mode,
            box_1024=box_1024_np,
            box_orig=box_orig_np,
            point_coords_1024=pt_coords_1024_np,
            point_coords_orig=pt_coords_orig_np,
            point_labels=pt_labels_np,
            raw_mask_orig=raw_mask_orig,
            final_mask_orig=final_mask_orig,
            raw_mask_1024=raw_mask_1024,
            prob_map_orig=prob_map_orig,
            cropped_rgb=None,
            fused_heatmap_1024=None,
            cache_hit=cache_hit,
            cache_key=key,
            fp16_active=self.fp16_active,
            timings_ms={
                "preprocess": pre_ms,
                "stage1_classify": 0.0,
                "prompt_gen": 0.0,
                "stage2_encode": encode_ms,
                "stage2_decode": decode_ms,
                "postprocess": post_ms,
                "total": (time.perf_counter() - t_total_0) * 1000.0,
            },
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
        local_files_only: bool = False,
        allow_unsafe_fallback: bool = False,
    ) -> "BrainTumorCascadedPipeline":
        """Khởi tạo pipeline hoàn chỉnh từ checkpoint ViT-LoRA và MedSAM-LoRA (xác thực chặt khóa khả huấn)."""
        from engine._common import (
            load_strict_trainable_weights,
            remap_vit_lora_state_dict,
            resolve_checkpoint_state_dict,
            safe_torch_load,
        )

        dev = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        vit_state = safe_torch_load(
            Path(vit_ckpt), map_location="cpu", allow_unsafe_fallback=allow_unsafe_fallback
        )
        sd, cfg_meta = resolve_checkpoint_state_dict(vit_state)

        if "head.weight" in sd and sd["head.weight"].ndim == 2:
            inferred_num_classes = int(sd["head.weight"].shape[0])
        else:
            inferred_num_classes = int(
                cfg_meta.get("num_classes") or (2 if cfg_meta.get("task") == "binary" else num_classes)
            )
        lora_a_tensor = next((v for k, v in sd.items() if "lora_A" in k and v.ndim == 2), None)
        inferred_r = int(
            cfg_meta.get("lora_r", lora_a_tensor.shape[0] if lora_a_tensor is not None else vit_lora_r)
        )
        inferred_alpha = int(cfg_meta.get("lora_alpha", vit_lora_alpha))
        if "box_head.lateral.0.weight" in sd and sd["box_head.lateral.0.weight"].ndim >= 1:
            inferred_sfp = int(sd["box_head.lateral.0.weight"].shape[0])
        else:
            inferred_sfp = int(cfg_meta.get("sfp_dim", 128))
        inferred_norm = str(cfg_meta.get("input_norm", "imagenet"))
        inferred_box_head = any(k.startswith("box_head.") for k in sd.keys())
        vit_model = ViTLoRA(
            num_classes=inferred_num_classes,
            lora_r=inferred_r,
            lora_alpha=inferred_alpha,
            use_box_head=use_box_head and inferred_box_head,
            sfp_dim=inferred_sfp,
            input_norm=inferred_norm,
            pretrained=True,
            local_files_only=local_files_only,
        )
        sd = remap_vit_lora_state_dict(sd, vit_model.state_dict().keys())
        load_strict_trainable_weights(vit_model, sd)

        msd = None
        inferred_ms_r = medsam_lora_r
        inferred_ms_alpha = medsam_lora_alpha
        if medsam_lora_ckpt is not None:
            medsam_ck = safe_torch_load(
                Path(medsam_lora_ckpt), map_location="cpu", allow_unsafe_fallback=allow_unsafe_fallback
            )
            msd, ms_cfg = resolve_checkpoint_state_dict(medsam_ck)
            ms_lora_a = next((v for k, v in msd.items() if "lora_A_" in k and v.ndim == 2), None)
            if isinstance(medsam_ck, dict):
                inferred_ms_r = int(
                    medsam_ck.get(
                        "lora_r",
                        ms_cfg.get("lora_r", ms_lora_a.shape[0] if ms_lora_a is not None else medsam_lora_r),
                    )
                )
                inferred_ms_alpha = float(medsam_ck.get("lora_alpha", ms_cfg.get("lora_alpha", medsam_lora_alpha)))
            elif ms_lora_a is not None:
                inferred_ms_r = int(ms_lora_a.shape[0])

        medsam_model = MedSamLoRA.from_checkpoint(
            medsam_base_ckpt,
            lora_r=inferred_ms_r,
            lora_alpha=inferred_ms_alpha,
            device=dev,
            verify=verify_medsam_md5,
        )
        if msd is not None:
            load_strict_trainable_weights(medsam_model, msd)

        return cls(vit_model=vit_model, medsam_model=medsam_model, config=config, device=dev)
