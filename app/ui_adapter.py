"""Backend integration, validation, failure-isolation, and overlay rendering adapter for Gradio 6 UI.

Implements `GradioBackendAdapterProtocol` from `app/ui_contracts.py` on top of the real
Week 7 pure-Python backend (`app/inference_service.py` and `app/tumor_area.py`).

Design invariants:
  * Pure Python + NumPy + OpenCV + PyTorch (NO `gradio` or `streamlit` imports).
  * Real model inference ONLY (zero mock/random predictions in production).
  * Lazy, thread-safe per-preset loading of `AutoInferenceService.from_preset(...)`
    with `local_files_only=True` by default for deterministic offline execution.
  * Strict failure isolation: every validation or runtime exception is caught cleanly,
    returning `UIDisplayPayload(ok=False, panel2_rgb=None)` and `UIAnalysisState=None`
    so stale results from previous scans never linger.
  * Zero fake visualizations: `early_exit` (`No Tumor`) or empty post-processed mask
    (`area_px == 0`) always renders unmodified native `original_rgb` with no fake box/mask.
  * Strict coordinate clipping via `clip_box_to_image` so out-of-bounds boxes never crash
    or draw outside `[0, W-1] × [0, H-1]`.
  * Instant Panel 2 overlay re-rendering (`rerender_overlay`) directly from cached
    `UIAnalysisState` without re-invoking ViT-LoRA or MedSAM-LoRA.
"""
from __future__ import annotations

import io
import math
import os
from pathlib import Path
import threading
from typing import Any, Callable, Mapping, Sequence
import warnings

import cv2
import numpy as np
from PIL import Image
import torch

from app.inference_service import (
    CLINICAL_DISCLAIMER,
    DATASET_PRESETS,
    DEFAULT_MAX_IMAGE_PIXELS,
    MIN_PREPROCESS_SIDE,
    AutoInferenceService,
    InferenceInputError,
    InferenceResult,
    resolve_preset_medsam_lora_ckpt,
    sanitize_image_to_rgb,
)
from app.tumor_area import compute_tumor_area, validate_pixel_spacing_mm
from app.ui_contracts import (
    DEFAULT_PRESET_NAME,
    EMPTY_MASK_OVERLAY_NOTE,
    NO_TUMOR_OVERLAY_NOTE,
    PRESET_ORDER,
    PROBABILITY_INTERPRETATION_NOTE,
    UI_SUPPORTED_EXTENSIONS,
    UNCALIBRATED_AREA_NOTE,
    DemoSampleSpec,
    GradioBackendAdapterProtocol,
    ModelLifecycleState,
    OverlayOptions,
    PresetCatalogEntry,
    UIAnalysisState,
    UIDisplayPayload,
    UIModelStatus,
    UIValidationResult,
    clip_box_to_image as _contract_clip_box_to_image,
)

__all__ = [
    "PRESET_DISPLAY_LABELS",
    "CURATED_DEMO_SAMPLES",
    "clip_box_to_image",
    "render_panel2_overlay",
    "GradioBackendAdapter",
]

PRESET_DISPLAY_LABELS: dict[str, str] = {
    "brisc2025": "BRISC 2025 (4 lớp — Hybrid LoRA, Mặc định)",
    "indk214": "indk214 (4 lớp — Box LoRA)",
    "navoneel": "Navoneel (2 lớp nhị phân — Weakly-Supervised)",
    "brats2020": "BraTS 2020 (3 kênh FLAIR/T1ce/T2 — 1.0×1.0 mm²)",
}

# Verified held-out test MRI samples on disk (anti-leakage test splits)
CURATED_DEMO_SAMPLES: dict[str, tuple[dict[str, Any], ...]] = {
    "brisc2025": (
        {
            "label": "Glioma — BRISC 2025 (Test)",
            "rel_path": "dataset/brisc2025/brisc2025/classification_task/test/glioma/brisc2025_test_00027_gl_ax_t1.jpg",
            "expected_class": "Glioma",
            "pixel_spacing_mm": None,
        },
        {
            "label": "Meningioma — BRISC 2025 (Test)",
            "rel_path": "dataset/brisc2025/brisc2025/classification_task/test/meningioma/brisc2025_test_00545_me_sa_t1.jpg",
            "expected_class": "Meningioma",
            "pixel_spacing_mm": None,
        },
        {
            "label": "Pituitary — BRISC 2025 (Test)",
            "rel_path": "dataset/brisc2025/brisc2025/classification_task/test/pituitary/brisc2025_test_01000_pi_sa_t1.jpg",
            "expected_class": "Pituitary",
            "pixel_spacing_mm": None,
        },
        {
            "label": "No Tumor — BRISC 2025 (Early Exit)",
            "rel_path": "dataset/brisc2025/brisc2025/classification_task/test/no_tumor/brisc2025_test_00699_no_sa_t1.jpg",
            "expected_class": "No Tumor",
            "pixel_spacing_mm": None,
        },
    ),
    "indk214": (
        {
            "label": "Glioma — indk214 (Test)",
            "rel_path": "dataset/indk214/DATASET/Segmentation/Glioma/enh_2124.png",
            "expected_class": "Glioma",
            "pixel_spacing_mm": None,
        },
    ),
    "navoneel": (),
    "brats2020": (
        {
            "label": "Glioma — BraTS 2020 (1.0×1.0 mm²)",
            "rel_path": "dataset/brats2020_png/images/volume_107_slice_87.png",
            "expected_class": "Glioma",
            "pixel_spacing_mm": (1.0, 1.0),
        },
    ),
}


def clip_box_to_image(
    box_xyxy: Sequence[float] | np.ndarray | None,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Delegate strictly to the shared contract coordinate clipper."""
    return _contract_clip_box_to_image(box_xyxy, width, height)


def _extract_path_str(file_input: Any) -> str | None:
    """Safely coerce a Gradio file input (`str`, `Path`, dict, or file-like `.name`) to string path."""
    if file_input is None:
        return None
    if isinstance(file_input, (str, os.PathLike)):
        s = os.fspath(file_input)
        s_str = s.decode("utf-8", errors="replace") if isinstance(s, bytes) else str(s)
        stripped = s_str.strip()
        return stripped if stripped else None
    if isinstance(file_input, Mapping):
        for key in ("path", "name"):
            val = file_input.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return None
    name_attr = getattr(file_input, "name", None)
    if isinstance(name_attr, str) and name_attr.strip():
        return name_attr.strip()
    return None


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _peek_image_header_size(raw_bytes: bytes) -> tuple[int, int] | None:
    """Inspect `(width, height)` from compressed image headers without decoding all pixels.

    Used as a fast pre-decode memory-bomb guard (e.g., blocks 10000×10000 PNG bombs before
    OpenCV allocates hundreds of megabytes of RAM).
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prev_limit = Image.MAX_IMAGE_PIXELS
            Image.MAX_IMAGE_PIXELS = None
            try:
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    w, h = im.size
                    return int(w), int(h)
            finally:
                Image.MAX_IMAGE_PIXELS = prev_limit
    except Exception:
        return None


def render_panel2_overlay(
    original_rgb: np.ndarray,
    mask_orig: np.ndarray | None,
    box_orig: Sequence[float] | np.ndarray | None = None,
    point_coords_orig: Sequence[Sequence[float]] | np.ndarray | None = None,
    point_labels: Sequence[int] | np.ndarray | None = None,
    *,
    early_exit: bool = False,
    overlay_opts: OverlayOptions | None = None,
) -> np.ndarray:
    """Render Panel 2 segmentation overlay at native `(H, W, 3)` uint8 resolution.

    Safety guarantees:
      * Preserves exact native `(H, W, 3)` resolution (zero resize/aspect distortion).
      * On `early_exit=True` or empty mask (`mask_orig.sum() == 0`), returns unmodified
        `original_rgb.copy()` with ZERO fake mask, ZERO fake contour, and ZERO fake box.
      * Respects live `OverlayOptions` (`mask_alpha`, `show_mask`, `show_box`,
        `show_contour`, `show_points`, semantic high-contrast RGB colors).
      * Strictly clips `box_orig` via `clip_box_to_image` so out-of-bounds or non-finite
        coordinates never raise errors or draw bogus edge artifacts.
      * Memory-efficient at 4096×4096: blends only foreground pixels inside `mask_orig`.
    """
    orig = np.asarray(original_rgb)
    if orig.ndim != 3 or orig.shape[2] != 3:
        raise ValueError(f"original_rgb phải có dạng (H, W, 3), nhận được shape={orig.shape}.")
    out = np.ascontiguousarray(orig, dtype=np.uint8).copy()
    h, w = int(out.shape[0]), int(out.shape[1])

    if early_exit or mask_orig is None:
        return out

    mask_bool = np.asarray(mask_orig) > 0
    if mask_bool.shape != (h, w):
        raise ValueError(f"Kích thước mặt nạ {mask_bool.shape} không khớp ảnh gốc {(h, w)}.")

    # Zero fake mask/box when post-processed mask is empty
    if not bool(mask_bool.any()):
        return out

    opts = overlay_opts if isinstance(overlay_opts, OverlayOptions) else OverlayOptions()
    alpha = float(np.clip(opts.mask_alpha, 0.0, 1.0))
    thickness = max(1, min(6, int(round(min(h, w) / 220.0))))

    # 1. Translucent tumor mask fill + crisp boundary contour
    if opts.show_mask and alpha > 0.0:
        mask_col_f = np.asarray(opts.mask_color_rgb, dtype=np.float32)
        blended = (1.0 - alpha) * out[mask_bool].astype(np.float32) + alpha * mask_col_f
        out[mask_bool] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
        if opts.show_contour and min(h, w) >= 4:
            contours, _ = cv2.findContours(
                mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if contours:
                cv2.drawContours(
                    out,
                    contours,
                    -1,
                    tuple(int(c) for c in opts.mask_color_rgb),
                    max(1, thickness),
                )

    # 2. High-contrast clipped bounding box
    if opts.show_box and box_orig is not None:
        clipped = clip_box_to_image(box_orig, w, h)
        if clipped is not None:
            x0, y0, x1, y1 = clipped
            cv2.rectangle(
                out,
                (x0, y0),
                (x1, y1),
                tuple(int(c) for c in opts.box_color_rgb),
                thickness,
            )

    # 3. Optional peak prompt points (disabled by default for clean radiology display)
    if opts.show_points and point_coords_orig is not None and point_labels is not None and min(h, w) >= 8:
        try:
            pts = np.asarray(point_coords_orig, dtype=np.float32).reshape(-1, 2)
            lbls = np.asarray(point_labels, dtype=np.int64).reshape(-1)
        except Exception:
            pts, lbls = np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.int64)
        radius = max(2, min(10, int(round(min(h, w) / 90.0))))
        for (px, py), lbl in zip(pts, lbls):
            fx, fy = float(px), float(py)
            if not (math.isfinite(fx) and math.isfinite(fy)):
                continue
            if fx < 0.0 or fy < 0.0 or fx > float(w - 1) or fy > float(h - 1):
                continue
            xi = int(max(0, min(w - 1, round(fx))))
            yi = int(max(0, min(h - 1, round(fy))))
            pt_col = tuple(int(c) for c in opts.point_color_rgb) if int(lbl) == 1 else (239, 68, 68)
            cv2.circle(out, (xi, yi), radius, pt_col, -1)
            cv2.circle(out, (xi, yi), radius, (15, 23, 42), max(1, thickness // 2))

    return out


class GradioBackendAdapter:
    """Thread-safe, lazy-loaded backend adapter implementing `GradioBackendAdapterProtocol`.

    Wraps real `AutoInferenceService.from_preset(...)` instances cached by preset name.
    Never fabricates predictions, masks, bounding boxes, or uncalibrated `mm²` values.
    """

    def __init__(
        self,
        *,
        root: str | Path = ".",
        device: str | None = None,
        local_files_only: bool = True,
        verify_medsam_md5: bool = False,
        max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
        service_factory: Callable[[str], AutoInferenceService] | None = None,
        preloaded_services: Mapping[str, AutoInferenceService] | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self._requested_device = device
        self.local_files_only = bool(local_files_only)
        self.verify_medsam_md5 = bool(verify_medsam_md5)
        self.max_image_pixels = int(max_image_pixels)
        if self.max_image_pixels <= 0:
            raise ValueError("max_image_pixels phải > 0.")
        self._service_factory = service_factory
        self._lock = threading.RLock()
        self._services: dict[str, AutoInferenceService] = {}
        self._load_errors: dict[str, str] = {}

        if preloaded_services:
            for k, svc in preloaded_services.items():
                self._services[str(k).lower().strip()] = svc

    # ------------------------------------------------------------------ Internal helpers
    def _default_device_str(self) -> str:
        if self._requested_device is not None:
            return str(self._requested_device)
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _resolve_repo_path(self, rel_or_abs: str | Path | None) -> Path | None:
        if rel_or_abs is None:
            return None
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.root / p)

    def _resolve_input_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.exists() or p.is_absolute():
            return p
        alt = self.root / p
        return alt if alt.exists() else p

    def _get_or_load_service(self, preset_key: str) -> AutoInferenceService:
        with self._lock:
            existing = self._services.get(preset_key)
            if existing is not None:
                return existing

            if self._service_factory is not None:
                try:
                    svc = self._service_factory(preset_key)
                except Exception as exc:
                    self._load_errors[preset_key] = f"{type(exc).__name__}: {exc}"
                    raise
                self._services[preset_key] = svc
                self._load_errors.pop(preset_key, None)
                return svc

            if preset_key not in DATASET_PRESETS:
                raise ValueError(
                    f"Preset không hợp lệ: {preset_key!r}. Chọn một trong {sorted(DATASET_PRESETS)}."
                )

            try:
                svc = AutoInferenceService.from_preset(
                    preset_key,
                    root=self.root,
                    device=self._requested_device,
                    verify_medsam_md5=self.verify_medsam_md5,
                    local_files_only=self.local_files_only,
                )
            except Exception as exc:
                self._load_errors[preset_key] = f"{type(exc).__name__}: {exc}"
                raise

            self._services[preset_key] = svc
            self._load_errors.pop(preset_key, None)
            return svc

    def get_service(self, preset_name: str = DEFAULT_PRESET_NAME) -> AutoInferenceService:
        """Lazily load (or return cached) `AutoInferenceService` for the requested preset."""
        key = str(preset_name or DEFAULT_PRESET_NAME).lower().strip()
        return self._get_or_load_service(key)

    def preload_preset(self, preset_name: str = DEFAULT_PRESET_NAME) -> UIModelStatus:
        """Optionally warm up a preset into memory (used by CLI startup if desired)."""
        key = str(preset_name or DEFAULT_PRESET_NAME).lower().strip()
        try:
            self._get_or_load_service(key)
        except Exception:
            pass
        return self.get_model_status(key)

    # ------------------------------------------------------------------ Protocol methods
    def clip_box_to_image(
        self,
        box_xyxy: Sequence[float] | np.ndarray | None,
        width: int,
        height: int,
    ) -> tuple[int, int, int, int] | None:
        return clip_box_to_image(box_xyxy, width, height)

    def get_model_status(self, preset_name: str = DEFAULT_PRESET_NAME) -> UIModelStatus:
        key = str(preset_name or DEFAULT_PRESET_NAME).lower().strip()
        with self._lock:
            svc = self._services.get(key)
            last_err = self._load_errors.get(key)

        spec = DATASET_PRESETS.get(key)
        if spec is None and svc is None:
            return UIModelStatus(
                preset_name=key,
                display_name=key,
                state="error",
                device=self._default_device_str(),
                medsam_weight_source="unavailable",
                num_classes=0,
                class_names=(),
                prompt_mode="unknown",
                preprocess_mode="raw",
                default_pixel_spacing_mm=None,
                vit_ckpt_path="",
                medsam_base_ckpt_path="",
                medsam_lora_ckpt_path=None,
                vit_ckpt_exists=False,
                medsam_base_ckpt_exists=False,
                medsam_lora_ckpt_exists=False,
                is_loaded_in_memory=False,
                message=f"Preset '{key}' không tồn tại. Chọn một trong: {', '.join(PRESET_ORDER)}.",
            )

        if spec is not None:
            vit_path = self._resolve_repo_path(spec["vit_ckpt"])
            base_path = self._resolve_repo_path(spec["medsam_base_ckpt"])
            lora_path = resolve_preset_medsam_lora_ckpt(key, root=self.root)
            vit_exists = bool(vit_path is not None and vit_path.is_file())
            base_exists = bool(base_path is not None and base_path.is_file())
            lora_exists = bool(lora_path is not None and lora_path.is_file())
            display_name = PRESET_DISPLAY_LABELS.get(key, key)
            num_classes = int(spec["num_classes"])
            class_names = tuple(str(c) for c in spec["class_names"])
            prompt_mode = str(spec["prompt_mode"])
            preprocess_mode = str(spec["default_preprocess_mode"])
            default_spacing = (
                tuple(float(v) for v in spec["default_pixel_spacing_mm"])
                if spec["default_pixel_spacing_mm"] is not None
                else None
            )
            vit_str = str(spec["vit_ckpt"])
            base_str = str(spec["medsam_base_ckpt"])
            if lora_path is not None:
                try:
                    lora_str = lora_path.relative_to(self.root).as_posix()
                except ValueError:
                    lora_str = str(lora_path)
            else:
                lora_str = None
        else:
            assert svc is not None
            vit_exists = base_exists = lora_exists = True
            display_name = PRESET_DISPLAY_LABELS.get(key, key)
            num_classes = len(svc.config.class_names)
            class_names = tuple(str(c) for c in svc.config.class_names)
            prompt_mode = str(svc.config.prompt_mode)
            preprocess_mode = str(svc.config.preprocess_mode)
            default_spacing = svc.config.default_pixel_spacing_mm
            vit_str = "<injected>"
            base_str = "<injected>"
            lora_str = "<injected>"

        if svc is not None:
            cstats = svc.cache_stats()
            weight_source = str(svc.medsam_weight_source)
            device_str = str(svc.device)
            state: ModelLifecycleState = "fallback" if weight_source == "medsam_base_fallback" else "loaded"
            if state == "fallback":
                msg = (
                    "Đã nạp mô hình (dùng MedSAM gốc medsam_vit_b.pth — "
                    "chưa có trọng số MedSAM-LoRA tinh chỉnh cục bộ cho preset này)."
                )
            else:
                msg = f"Đã nạp mô hình trên {device_str.upper()} ({weight_source}) — sẵn sàng suy luận."
            return UIModelStatus(
                preset_name=key,
                display_name=display_name,
                state=state,
                device=device_str,
                medsam_weight_source=weight_source,
                num_classes=num_classes,
                class_names=class_names,
                prompt_mode=prompt_mode,
                preprocess_mode=preprocess_mode,
                default_pixel_spacing_mm=default_spacing,
                vit_ckpt_path=vit_str,
                medsam_base_ckpt_path=base_str,
                medsam_lora_ckpt_path=lora_str,
                vit_ckpt_exists=vit_exists,
                medsam_base_ckpt_exists=base_exists,
                medsam_lora_ckpt_exists=lora_exists,
                is_loaded_in_memory=True,
                cache_size=int(cstats.get("size", 0)),
                cache_hits=int(cstats.get("hits", 0)),
                cache_misses=int(cstats.get("misses", 0)),
                message=msg,
            )

        # Not loaded in memory yet — check checkpoint health or previous load error
        missing_files: list[str] = []
        if not vit_exists:
            missing_files.append(vit_str)
        if not base_exists:
            missing_files.append(base_str)
        if lora_str is not None and not lora_exists:
            missing_files.append(lora_str)

        weight_source = "medsam_lora" if lora_str is not None else "medsam_base_fallback"
        if last_err:
            state = "error"
            msg = f"Lỗi nạp mô hình trước đó: {last_err}"
        elif missing_files:
            state = "error"
            msg = f"Thiếu tệp checkpoint cục bộ: {', '.join(missing_files)}"
        elif weight_source == "medsam_base_fallback":
            state = "fallback"
            msg = (
                "Sẵn sàng nạp lười — dùng MedSAM gốc (medsam_vit_b.pth) "
                "do trọng số MedSAM-LoRA BraTS 2020 chưa có cục bộ."
            )
        else:
            state = "lazy"
            msg = "Sẵn sàng nạp tự động khi chạy phân tích (đầy đủ checkpoint cục bộ)."

        return UIModelStatus(
            preset_name=key,
            display_name=display_name,
            state=state,
            device=self._default_device_str(),
            medsam_weight_source=weight_source,
            num_classes=num_classes,
            class_names=class_names,
            prompt_mode=prompt_mode,
            preprocess_mode=preprocess_mode,
            default_pixel_spacing_mm=default_spacing,
            vit_ckpt_path=vit_str,
            medsam_base_ckpt_path=base_str,
            medsam_lora_ckpt_path=lora_str,
            vit_ckpt_exists=vit_exists,
            medsam_base_ckpt_exists=base_exists,
            medsam_lora_ckpt_exists=lora_exists,
            is_loaded_in_memory=False,
            cache_size=0,
            cache_hits=0,
            cache_misses=0,
            message=msg,
        )

    def list_presets(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        ordered_keys = list(PRESET_ORDER) + [k for k in DATASET_PRESETS if k not in PRESET_ORDER]
        for key in ordered_keys:
            spec = DATASET_PRESETS.get(key)
            if spec is None:
                continue
            status = self.get_model_status(key)
            samples: list[DemoSampleSpec] = []
            for sample in CURATED_DEMO_SAMPLES.get(key, ()):
                cand = self.root / sample["rel_path"]
                if cand.is_file():
                    sp = sample.get("pixel_spacing_mm")
                    samples.append(
                        DemoSampleSpec(
                            label=str(sample["label"]),
                            path=str(cand.resolve()),
                            preset=key,
                            expected_class=str(sample["expected_class"]),
                            pixel_spacing_mm=(float(sp[0]), float(sp[1])) if sp is not None else None,
                        )
                    )
            entry: PresetCatalogEntry = {
                "key": key,
                "label": PRESET_DISPLAY_LABELS.get(key, key),
                "description": str(spec["description"]),
                "num_classes": int(spec["num_classes"]),
                "class_names": [str(c) for c in spec["class_names"]],
                "default_preprocess_mode": str(spec["default_preprocess_mode"]),
                "default_pixel_spacing_mm": (
                    (float(spec["default_pixel_spacing_mm"][0]), float(spec["default_pixel_spacing_mm"][1]))
                    if spec["default_pixel_spacing_mm"] is not None
                    else None
                ),
                "medsam_weight_source": status.medsam_weight_source,
                "available": status.state != "error",
                "samples": samples,
            }
            entries.append(dict(entry))
        return entries

    def inspect_uploaded_file(self, file_path: str | None) -> UIValidationResult:
        raw = _extract_path_str(file_path)
        if raw is None:
            return UIValidationResult(ok=False, is_empty=True, file_path=None, filename="")

        p = self._resolve_input_path(raw)
        filename = p.name or raw

        if not p.exists():
            return UIValidationResult(
                ok=False,
                is_empty=False,
                file_path=str(p),
                filename=filename,
                error_code="FILE_NOT_FOUND",
                error_message=f"Không tìm thấy tệp ảnh MRI: '{filename}'.",
            )
        if not p.is_file():
            return UIValidationResult(
                ok=False,
                is_empty=False,
                file_path=str(p),
                filename=filename,
                error_code="CORRUPT_IMAGE",
                error_message=f"Đường dẫn '{filename}' không phải tệp tin hợp lệ.",
            )

        ext = p.suffix.lower()
        if ext not in UI_SUPPORTED_EXTENSIONS:
            supported_str = ", ".join(sorted(UI_SUPPORTED_EXTENSIONS))
            return UIValidationResult(
                ok=False,
                is_empty=False,
                file_path=str(p),
                filename=filename,
                error_code="UNSUPPORTED_FORMAT",
                error_message=(
                    f"Định dạng tệp '{ext or '(không có đuôi)'}' không được hỗ trợ cho ảnh MRI. "
                    f"Vui lòng chọn tệp ảnh hợp lệ ({supported_str})."
                ),
            )

        try:
            file_size = int(p.stat().st_size)
        except OSError as exc:
            return UIValidationResult(
                ok=False,
                is_empty=False,
                file_path=str(p),
                filename=filename,
                error_code="CORRUPT_IMAGE",
                error_message=f"Không thể đọc thông tin tệp '{filename}': {exc}",
            )

        if file_size <= 0:
            return UIValidationResult(
                ok=False,
                is_empty=False,
                file_path=str(p),
                filename=filename,
                file_size_bytes=0,
                error_code="CORRUPT_IMAGE",
                error_message=f"Tệp ảnh '{filename}' bị rỗng (0 byte) hoặc chưa hoàn tất tải lên.",
            )

        try:
            buf = np.fromfile(str(p), dtype=np.uint8)
        except OSError as exc:
            return UIValidationResult(
                ok=False,
                is_empty=False,
                file_path=str(p),
                filename=filename,
                file_size_bytes=file_size,
                error_code="CORRUPT_IMAGE",
                error_message=f"Lỗi đọc dữ liệu tệp '{filename}': {exc}",
            )

        if buf.size == 0:
            return UIValidationResult(
                ok=False,
                is_empty=False,
                file_path=str(p),
                filename=filename,
                file_size_bytes=0,
                error_code="CORRUPT_IMAGE",
                error_message=f"Tệp ảnh '{filename}' không có dữ liệu (0 byte).",
            )

        # Fast pre-decode memory-bomb guard using compressed image headers
        header_wh = _peek_image_header_size(buf.tobytes())
        if header_wh is not None:
            hw_w, hw_h = header_wh
            if hw_w > 0 and hw_h > 0 and (hw_w * hw_h) > self.max_image_pixels:
                return UIValidationResult(
                    ok=False,
                    is_empty=False,
                    file_path=str(p),
                    filename=filename,
                    width=hw_w,
                    height=hw_h,
                    file_size_bytes=file_size,
                    error_code="IMAGE_TOO_LARGE",
                    error_message=(
                        f"Ảnh quá lớn ({hw_w:,} × {hw_h:,} = {hw_w * hw_h:,} px), "
                        f"vượt ngưỡng bảo vệ bộ nhớ {self.max_image_pixels:,} px."
                    ),
                )

        try:
            decoded = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        except Exception as exc:
            return UIValidationResult(
                ok=False,
                is_empty=False,
                file_path=str(p),
                filename=filename,
                file_size_bytes=file_size,
                error_code="CORRUPT_IMAGE",
                error_message=f"Không thể giải mã ảnh '{filename}' (tệp hỏng): {exc}",
            )

        if decoded is None:
            return UIValidationResult(
                ok=False,
                is_empty=False,
                file_path=str(p),
                filename=filename,
                file_size_bytes=file_size,
                error_code="CORRUPT_IMAGE",
                error_message=f"Không thể giải mã ảnh '{filename}' — tệp bị hỏng hoặc sai nội dung ảnh.",
            )

        raw_channels = 1 if decoded.ndim == 2 else int(decoded.shape[2])
        raw_dtype = str(decoded.dtype)

        try:
            preview_rgb, warns = sanitize_image_to_rgb(
                decoded,
                input_color="bgr",
                max_image_pixels=self.max_image_pixels,
                strict_finite=False,
            )
        except InferenceInputError as exc:
            return UIValidationResult(
                ok=False,
                is_empty=False,
                file_path=str(p),
                filename=filename,
                file_size_bytes=file_size,
                error_code=exc.code,
                error_message=exc.message,
            )
        except Exception as exc:
            return UIValidationResult(
                ok=False,
                is_empty=False,
                file_path=str(p),
                filename=filename,
                file_size_bytes=file_size,
                error_code="CORRUPT_IMAGE",
                error_message=f"Lỗi chuẩn hóa ảnh '{filename}': {exc}",
            )

        h, w = int(preview_rgb.shape[0]), int(preview_rgb.shape[1])
        all_warnings = list(warns)
        if min(h, w) < MIN_PREPROCESS_SIDE:
            all_warnings.append(
                f"Ảnh có độ phân giải rất nhỏ ({w} × {h} px < {MIN_PREPROCESS_SIDE} px): "
                "hệ thống sẽ tự động bỏ qua bước cắt hộp sọ & CLAHE khi suy luận."
            )

        dims_label = f"{w} × {h} px · {raw_channels} ch ({raw_dtype})"
        return UIValidationResult(
            ok=True,
            is_empty=False,
            file_path=str(p),
            filename=filename,
            preview_rgb=preview_rgb,
            width=w,
            height=h,
            channels=raw_channels,
            dtype_str=raw_dtype,
            file_size_bytes=file_size,
            dimensions_label=dims_label,
            warnings=_dedupe_preserve_order(all_warnings),
            error_code=None,
            error_message=None,
        )

    def rerender_overlay(
        self,
        state: UIAnalysisState | None,
        overlay_opts: OverlayOptions | None = None,
    ) -> np.ndarray | None:
        if state is None or state.original_rgb is None:
            return None
        opts = overlay_opts if isinstance(overlay_opts, OverlayOptions) else OverlayOptions()
        return render_panel2_overlay(
            state.original_rgb,
            state.mask_orig,
            box_orig=state.clipped_box_orig if state.clipped_box_orig is not None else state.box_orig,
            point_coords_orig=state.point_coords_orig,
            point_labels=state.point_labels,
            early_exit=bool(state.early_exit),
            overlay_opts=opts,
        )

    def analyze_mri(
        self,
        file_path: str | None,
        preset_name: str = DEFAULT_PRESET_NAME,
        pixel_spacing_mm: tuple[float, float] | None = None,
        overlay_opts: OverlayOptions | None = None,
        include_heatmap: bool = False,
    ) -> tuple[UIDisplayPayload, UIAnalysisState | None]:
        preset_key = str(preset_name or DEFAULT_PRESET_NAME).lower().strip()
        opts = overlay_opts if isinstance(overlay_opts, OverlayOptions) else OverlayOptions()

        # 1. Validate & decode file cleanly before touching any model
        validation = self.inspect_uploaded_file(file_path)
        if validation.is_empty:
            return (
                UIDisplayPayload(
                    ok=False,
                    panel1_rgb=None,
                    panel2_rgb=None,
                    preset_name=preset_key,
                    error_code="NO_FILE",
                    error_message="Vui lòng tải lên tệp ảnh MRI hoặc chọn một ảnh mẫu trước khi phân tích.",
                    disclaimer=CLINICAL_DISCLAIMER,
                    model_status=self.get_model_status(preset_key),
                ),
                None,
            )

        if not validation.ok or validation.preview_rgb is None:
            return (
                UIDisplayPayload(
                    ok=False,
                    panel1_rgb=None,
                    panel2_rgb=None,
                    filename=validation.filename,
                    orig_shape=(validation.height, validation.width),
                    dimensions_label=validation.dimensions_label,
                    preset_name=preset_key,
                    warnings=list(validation.warnings),
                    error_code=validation.error_code or "INVALID_INPUT",
                    error_message=validation.error_message or "Tệp đầu vào không hợp lệ.",
                    disclaimer=CLINICAL_DISCLAIMER,
                    model_status=self.get_model_status(preset_key),
                ),
                None,
            )

        # 2. Validate optional pixel spacing strictly (NEVER fabricate mm²)
        try:
            validated_spacing = validate_pixel_spacing_mm(pixel_spacing_mm)
        except ValueError as exc:
            return (
                UIDisplayPayload(
                    ok=False,
                    panel1_rgb=validation.preview_rgb,
                    panel2_rgb=None,
                    filename=validation.filename,
                    orig_shape=(validation.height, validation.width),
                    dimensions_label=validation.dimensions_label,
                    preset_name=preset_key,
                    warnings=list(validation.warnings),
                    error_code="INVALID_SPACING",
                    error_message=str(exc),
                    disclaimer=CLINICAL_DISCLAIMER,
                    model_status=self.get_model_status(preset_key),
                ),
                None,
            )

        # 3. Validate preset existence before loading
        with self._lock:
            known_preset = (preset_key in DATASET_PRESETS) or (preset_key in self._services)
        if not known_preset and self._service_factory is None:
            return (
                UIDisplayPayload(
                    ok=False,
                    panel1_rgb=validation.preview_rgb,
                    panel2_rgb=None,
                    filename=validation.filename,
                    orig_shape=(validation.height, validation.width),
                    dimensions_label=validation.dimensions_label,
                    preset_name=preset_key,
                    warnings=list(validation.warnings),
                    error_code="INVALID_PRESET",
                    error_message=f"Preset mô hình không hợp lệ: '{preset_key}'.",
                    disclaimer=CLINICAL_DISCLAIMER,
                    model_status=self.get_model_status(preset_key),
                ),
                None,
            )

        # 4. Lazy-load service & execute real Auto-Only inference with strict failure isolation
        try:
            service = self._get_or_load_service(preset_key)
            inf_res: InferenceResult = service.predict_image(
                validation.preview_rgb,
                input_color="rgb",
                pixel_spacing_mm=validated_spacing,
                return_heatmap=bool(include_heatmap),
            )
        except InferenceInputError as exc:
            return (
                UIDisplayPayload(
                    ok=False,
                    panel1_rgb=validation.preview_rgb,
                    panel2_rgb=None,
                    filename=validation.filename,
                    orig_shape=(validation.height, validation.width),
                    dimensions_label=validation.dimensions_label,
                    preset_name=preset_key,
                    warnings=list(validation.warnings),
                    error_code=exc.code,
                    error_message=exc.message,
                    disclaimer=CLINICAL_DISCLAIMER,
                    model_status=self.get_model_status(preset_key),
                ),
                None,
            )
        except Exception as exc:
            return (
                UIDisplayPayload(
                    ok=False,
                    panel1_rgb=validation.preview_rgb,
                    panel2_rgb=None,
                    filename=validation.filename,
                    orig_shape=(validation.height, validation.width),
                    dimensions_label=validation.dimensions_label,
                    preset_name=preset_key,
                    warnings=list(validation.warnings),
                    error_code="INFERENCE_ERROR",
                    error_message=f"Lỗi suy luận mô hình ({type(exc).__name__}): {exc}",
                    disclaimer=CLINICAL_DISCLAIMER,
                    model_status=self.get_model_status(preset_key),
                ),
                None,
            )

        # 5. Post-inference integrity checks (exact alignment, honest calibration, zero fake mask/box)
        try:
            original_rgb = np.ascontiguousarray(inf_res.original_rgb, dtype=np.uint8)
            h, w = int(original_rgb.shape[0]), int(original_rgb.shape[1])
            mask_orig = np.asarray(inf_res.mask_orig, dtype=bool)
            if mask_orig.shape != (h, w):
                raise RuntimeError(
                    f"Mặt nạ phân vùng {mask_orig.shape} không khớp kích thước ảnh gốc {(h, w)}."
                )

            early_exit = bool(inf_res.early_exit)
            has_tumor = bool(inf_res.has_tumor)
            if early_exit:
                mask_orig = np.zeros((h, w), dtype=bool)

            # Recompute tumor area strictly from caller's validated_spacing (never infer mm² if None!)
            area_res = compute_tumor_area(mask_orig, pixel_spacing_mm=validated_spacing)
            area_px = int(area_res.area_px)
            mask_is_empty = area_px == 0
            total_px = max(1, h * w)
            slice_area_pct = round(100.0 * float(area_px) / float(total_px), 4)

            raw_box_tuple: tuple[float, float, float, float] | None = None
            if inf_res.box_orig is not None and len(inf_res.box_orig) == 4:
                try:
                    bvals = [float(v) for v in inf_res.box_orig]
                    if all(math.isfinite(v) for v in bvals):
                        raw_box_tuple = (bvals[0], bvals[1], bvals[2], bvals[3])
                except (TypeError, ValueError):
                    raw_box_tuple = None

            all_warnings = list(validation.warnings) + list(inf_res.warnings)

            if early_exit or mask_is_empty:
                clipped_box: tuple[int, int, int, int] | None = None
            else:
                clipped_box = self.clip_box_to_image(inf_res.box_orig, w, h)
                if raw_box_tuple is not None and clipped_box is None:
                    all_warnings.append(
                        "Khung Bounding Box dự đoán nằm hoàn toàn ngoài biên ảnh nên đã được ẩn an toàn."
                    )

            if early_exit:
                overlay_note = NO_TUMOR_OVERLAY_NOTE
            elif mask_is_empty:
                overlay_note = EMPTY_MASK_OVERLAY_NOTE
                all_warnings.append(
                    "Cảnh báo: Mô hình đánh dấu nghi ngờ có u nhưng mặt nạ phân vùng rỗng (0 px) "
                    "sau ngưỡng hóa/hậu xử lý; hệ thống không vẽ mặt nạ hoặc khung giả."
                )
            else:
                if area_res.area_mm2 is not None:
                    overlay_note = (
                        f"Đã khoanh vùng {area_px:,} px ({slice_area_pct:.2f}% lát cắt · "
                        f"{area_res.area_mm2:,.2f} mm²)."
                    )
                else:
                    overlay_note = f"Đã khoanh vùng {area_px:,} px ({slice_area_pct:.2f}% lát cắt)."

            if area_res.is_calibrated and area_res.pixel_spacing_mm is not None:
                dy_mm, dx_mm = area_res.pixel_spacing_mm
                calibration_note = f"Đã hiệu chuẩn Pixel Spacing: {dy_mm:g} × {dx_mm:g} mm/px"
            else:
                calibration_note = UNCALIBRATED_AREA_NOTE

            class_probs = {str(k): float(v) for k, v in inf_res.class_probs.items()}
            pred_label = str(inf_res.pred_label)
            tumor_prob = float(inf_res.tumor_prob)
            if pred_label in class_probs:
                confidence_prob = float(class_probs[pred_label])
            elif early_exit:
                confidence_prob = max(0.0, min(1.0, 1.0 - tumor_prob))
            else:
                confidence_prob = max(0.0, min(1.0, tumor_prob))

            point_coords_list = (
                [[float(x), float(y)] for x, y in inf_res.point_coords_orig]
                if (not early_exit and not mask_is_empty and inf_res.point_coords_orig is not None)
                else None
            )
            point_labels_list = (
                [int(v) for v in inf_res.point_labels]
                if (point_coords_list is not None and inf_res.point_labels is not None)
                else None
            )

            state = UIAnalysisState(
                file_path=validation.file_path,
                filename=validation.filename,
                preset_name=preset_key,
                original_rgb=original_rgb,
                mask_orig=mask_orig,
                has_tumor=has_tumor,
                early_exit=early_exit,
                box_orig=None if (early_exit or mask_is_empty) else raw_box_tuple,
                clipped_box_orig=clipped_box,
                point_coords_orig=point_coords_list,
                point_labels=point_labels_list,
                pred_label=pred_label,
                tumor_prob=tumor_prob,
                area_px=area_px,
                area_mm2=area_res.area_mm2,
                is_calibrated=area_res.is_calibrated,
                heatmap_orig=(
                    None if early_exit else getattr(inf_res, "heatmap_orig", None)
                ),
            )

            panel2_rgb = self.rerender_overlay(state, opts)
            model_status = self.get_model_status(preset_key)

            status_message = str(inf_res.status_message)
            if not early_exit and mask_is_empty:
                status_message = (
                    f"Phát hiện tín hiệu nghi ngờ ({pred_label}, P(Tumor) = {tumor_prob:.1%}) "
                    "nhưng mặt nạ phân vùng rỗng (0 px)."
                )
            elif not early_exit and not area_res.is_calibrated and inf_res.area.is_calibrated:
                status_message = (
                    f"Phát hiện vùng nghi ngờ khối u ({pred_label}, P(Tumor) = {tumor_prob:.1%}) — "
                    f"Diện tích: {area_res.display_text}."
                )

            payload = UIDisplayPayload(
                ok=True,
                panel1_rgb=original_rgb,
                panel2_rgb=panel2_rgb,
                filename=validation.filename,
                orig_shape=(h, w),
                dimensions_label=validation.dimensions_label or f"{w} × {h} px",
                has_tumor=has_tumor,
                early_exit=early_exit,
                pred_class=int(inf_res.pred_class),
                pred_label=pred_label,
                tumor_prob=tumor_prob,
                confidence_prob=confidence_prob,
                class_probs=class_probs,
                num_classes=max(len(class_probs), len(model_status.class_names) or 4),
                probability_note=PROBABILITY_INTERPRETATION_NOTE,
                mask_is_empty=mask_is_empty,
                heatmap_available=state.heatmap_orig is not None,
                area_px=area_px,
                slice_area_pct=slice_area_pct,
                area_mm2=area_res.area_mm2,
                pixel_spacing_mm=area_res.pixel_spacing_mm,
                is_calibrated=area_res.is_calibrated,
                area_display_text=area_res.display_text,
                calibration_note=calibration_note,
                overlay_status_note=overlay_note,
                box_orig_clipped=clipped_box,
                preset_name=preset_key,
                medsam_weight_source=str(inf_res.medsam_weight_source),
                prompt_mode_used=inf_res.prompt_mode_used,
                preprocess_mode_used=str(service.config.preprocess_mode),
                latency_ms=float(inf_res.latency_ms),
                timings_ms={str(k): float(v) for k, v in inf_res.timings_ms.items()},
                cache_hit=bool(inf_res.cache_hit),
                fp16_active=bool(inf_res.fp16_active),
                status_message=status_message,
                warnings=_dedupe_preserve_order(all_warnings),
                disclaimer=str(inf_res.disclaimer or CLINICAL_DISCLAIMER),
                error_code=None,
                error_message=None,
                model_status=model_status,
            )
            return payload, state
        except Exception as exc:
            return (
                UIDisplayPayload(
                    ok=False,
                    panel1_rgb=validation.preview_rgb,
                    panel2_rgb=None,
                    filename=validation.filename,
                    orig_shape=(validation.height, validation.width),
                    dimensions_label=validation.dimensions_label,
                    preset_name=preset_key,
                    warnings=list(validation.warnings),
                    error_code="POSTPROCESS_ERROR",
                    error_message=f"Lỗi xử lý kết quả phân vùng ({type(exc).__name__}): {exc}",
                    disclaimer=CLINICAL_DISCLAIMER,
                    model_status=self.get_model_status(preset_key),
                ),
                None,
            )


# Shared alias for FastAPI / Next.js studio & backward compatibility
StudioBackendAdapter = GradioBackendAdapter

# Static protocol verification at import time
assert issubclass(GradioBackendAdapter, GradioBackendAdapterProtocol)
