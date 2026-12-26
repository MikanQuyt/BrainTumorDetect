"""Dịch vụ Suy luận Chế độ Tự động (Tuần 7 — Nhiệm vụ Quyết, theo Kế hoạch rút gọn Tuần 4–8).

Mục tiêu thiết kế:
  * Đóng gói pipeline hợp nhất hai nhánh (`BrainTumorCascadedPipeline`) thành lớp dịch vụ Python thuần,
    sẵn sàng để giao diện 3 khung (Gradio/Streamlit — do Nguyễn Phước Hoàng Quân phụ trách riêng) gọi trực tiếp:
      - Khung 1: `original_rgb` — ảnh MRI gốc đã chuẩn hóa RGB `uint8` đúng kích thước `(H, W, 3)`.
      - Khung 2: `overlay_rgb` — ảnh chồng mặt nạ khối u kèm khung Bounding Box (và điểm đỉnh nếu dùng Hybrid).
      - Khung 3: xác suất từng lớp bệnh (`class_probs`), nhãn dự đoán (`pred_label`), cờ ngắt sớm (`early_exit`),
        diện tích khối u (`area`: `area_px` và `area_mm2` nếu có `pixel_spacing_mm`), và độ trễ (`latency_ms`).
  * CHỈ cung cấp chế độ tự động (Auto-Only Mode): không phơi bày API tương tác click/vẽ hộp, không tính
    đường kính Feret hay Tumor-to-Brain Ratio theo đúng phạm vi `kehoach_rutgon.pdf`.
  * An toàn đa luồng (`threading.RLock` bọc tiến trình suy luận + `ImageEmbeddingCache` LRU an toàn đa luồng).
  * Xử lý ngoại lệ có cấu trúc (`InferenceInputError` với mã lỗi rõ ràng & `safe_predict_*`) cho mọi đầu vào
    thực tế hoặc khắc nghiệt: đường dẫn Unicode tiếng Việt, tệp hỏng/sai định dạng, ảnh `1x1`..`4096x4096`,
    ảnh 16-bit (`uint16`), `float64`, `NaN`/`Inf`, ảnh xám/RGBA.

Lưu ý: Không import `gradio` hay `streamlit` trong mô-đun này để giữ tách biệt hoàn toàn lớp backend và lớp UI.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch

from app.tumor_area import TumorAreaResult, compute_tumor_area, validate_pixel_spacing_mm
from engine._common import load_yaml_config
from models.cascaded_pipeline import BrainTumorCascadedPipeline, PipelineConfig, PipelineResult
from utils.postprocess import PostProcessConfig

__all__ = [
    "CLINICAL_DISCLAIMER",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "DATASET_PRESETS",
    "resolve_preset_medsam_lora_ckpt",
    "InferenceInputError",
    "InferenceConfig",
    "InferenceResult",
    "InferenceResponse",
    "AutoInferenceService",
    "sanitize_image_to_rgb",
    "load_image_from_path",
    "render_overlay_rgb",
    "run_auto_inference",
]

CLINICAL_DISCLAIMER = (
    "Công cụ chỉ phục vụ mục đích nghiên cứu học thuật và hỗ trợ sàng lọc, khoanh vùng sơ bộ trên ảnh MRI 2D; "
    "KHÔNG thay thế chẩn đoán lâm sàng của bác sĩ chuyên khoa Chẩn đoán hình ảnh."
)

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)

DEFAULT_MAX_IMAGE_PIXELS: int = 64_000_000  # Cho phép tới 4096x4096 (16.7M px), chặn bomb > 64M px
MIN_PREPROCESS_SIDE: int = 16               # Ảnh nhỏ hơn 16px bỏ qua cắt sọ/CLAHE để tránh méo/lỗi


class InferenceInputError(ValueError):
    """Ngoại lệ có cấu trúc cho đầu vào không hợp lệ ở lớp backend suy luận."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.details: dict[str, Any] = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.code,
            "error_message": self.message,
            "error_details": self.details,
        }


# Bảng cấu hình preset ứng với các trọng số cục bộ hiện có trong checkpoints/
DATASET_PRESETS: dict[str, dict[str, Any]] = {
    "brisc2025": {
        "description": "DS3 BRISC 2025 (4 lớp đa bệnh lý, ViT-LoRA + BoxHead + MedSAM-LoRA Hybrid)",
        "vit_ckpt": "checkpoints/tuan3/hai/multiclass/best_lora.pt",
        "medsam_base_ckpt": "checkpoints/medsam_vit_b.pth",
        "medsam_lora_ckpt": "checkpoints/tuan4/hai/hybrid/best_medsam_lora.pt",
        "num_classes": 4,
        "class_names": ("No Tumor", "Glioma", "Meningioma", "Pituitary"),
        "use_box_head": True,
        "auto_prompt_mode": "auto",
        "prompt_mode": "hybrid",
        "detection_threshold": 0.35,
        "box_padding": 0.0,
        "mask_threshold": 0.50,
        "vit_interpolation": cv2.INTER_AREA,
        "sam_norm_mode": "minmax",
        "default_preprocess_mode": "raw",
        "default_pixel_spacing_mm": None,
    },
    "indk214": {
        "description": "DS2 indk214 (4 lớp đa bệnh lý, ViT-LoRA Huy + MedSAM-LoRA Huy Box)",
        "vit_ckpt": "checkpoints/tuan3/huy/ds2/fold_01/loss_best.pth",
        "medsam_base_ckpt": "checkpoints/medsam_vit_b.pth",
        "medsam_lora_ckpt": "checkpoints/tuan4/huy/ds2/loss_best.pth",
        "num_classes": 4,
        "class_names": ("No Tumor", "Glioma", "Meningioma", "Pituitary"),
        "use_box_head": True,
        "auto_prompt_mode": "auto",
        "prompt_mode": "box",
        "detection_threshold": 0.40,
        "box_padding": 0.0,
        "mask_threshold": 0.50,
        "vit_interpolation": cv2.INTER_LINEAR,
        "sam_norm_mode": "minmax",
        "default_preprocess_mode": "raw",
        "default_pixel_spacing_mm": None,
    },
    "navoneel": {
        "description": "DS1 Navoneel (2 lớp nhị phân Có/Không u, Weakly-Supervised AutoPrompt + MedSAM-LoRA DS2)",
        "vit_ckpt": "checkpoints/tuan3/huy/ds1/fold_04/loss_best.pth",
        "medsam_base_ckpt": "checkpoints/medsam_vit_b.pth",
        "medsam_lora_ckpt": "checkpoints/tuan4/huy/ds2/loss_best.pth",
        "num_classes": 2,
        "class_names": ("No Tumor", "Tumor"),
        "use_box_head": False,
        "auto_prompt_mode": "weakly_supervised",
        "prompt_mode": "box",
        "detection_threshold": 0.40,
        "box_padding": 0.0,
        "mask_threshold": 0.50,
        "vit_interpolation": cv2.INTER_LINEAR,
        "sam_norm_mode": "minmax",
        "default_preprocess_mode": "raw",
        "default_pixel_spacing_mm": None,
    },
    "brats2020": {
        "description": "DS4 BraTS 2020 (3 kênh [FLAIR, T1ce, T2], 1.0x1.0 mm² SRI24; tự dùng MedSAM-LoRA nếu có trong checkpoints/tuan4/bao/)",
        "vit_ckpt": "checkpoints/tuan3/bao/loss_best.pth",
        "medsam_base_ckpt": "checkpoints/medsam_vit_b.pth",
        "medsam_lora_ckpt": None,  # Trọng số LoRA Tuần 4 của Bảo lưu trên Google Drive; tự phát hiện nếu đặt vào checkpoints/tuan4/bao/
        "medsam_lora_candidates": (
            "checkpoints/tuan4/bao/best_medsam_lora.pt",
            "checkpoints/tuan4/bao/loss_best.pth",
        ),
        "num_classes": 4,
        "class_names": ("No Tumor", "Glioma", "Meningioma", "Pituitary"),
        "use_box_head": True,
        "auto_prompt_mode": "auto",
        "prompt_mode": "box",
        "detection_threshold": 0.35,
        "box_padding": 0.0,
        "mask_threshold": 0.50,
        "vit_interpolation": cv2.INTER_AREA,
        "sam_norm_mode": "minmax",
        "default_preprocess_mode": "preprocessed",
        "default_pixel_spacing_mm": (1.0, 1.0),
    },
}


def resolve_preset_medsam_lora_ckpt(
    preset_name: str,
    root: str | Path = ".",
) -> Path | None:
    """Tìm tệp trọng số MedSAM-LoRA cho preset (ưu tiên `medsam_lora_ckpt`, sau đó quét `medsam_lora_candidates`)."""
    key = str(preset_name).lower().strip()
    spec = DATASET_PRESETS.get(key)
    if spec is None:
        return None
    base_dir = Path(root)

    primary = spec.get("medsam_lora_ckpt")
    if primary is not None:
        p = Path(primary)
        return p if p.is_absolute() else (base_dir / p)

    for rel in spec.get("medsam_lora_candidates", ()):
        cand = Path(rel)
        cand = cand if cand.is_absolute() else (base_dir / cand)
        if cand.is_file():
            return cand
    return None


@dataclass
class InferenceConfig:
    """Cấu hình cho dịch vụ suy luận tự động Tuần 7 (Auto-Only Backend)."""

    preprocess_mode: str = "raw"  # "raw" (cắt sọ + CLAHE) | "preprocessed" (tắt cắt sọ + CLAHE)
    detection_threshold: float = 0.35
    no_tumor_class: int = 0
    class_names: tuple[str, ...] = ("No Tumor", "Glioma", "Meningioma", "Pituitary")
    auto_prompt_mode: str = "auto"
    prompt_mode: str = "hybrid"   # "hybrid" | "box"
    box_padding: float = 0.0
    mask_threshold: float = 0.50
    use_fp16: bool = True
    enable_embedding_cache: bool = True
    cache_max_size: int = 64
    cache_on_cpu: bool = False
    merge_lora_weights: bool = False
    vit_interpolation: int = cv2.INTER_AREA
    sam_norm_mode: str = "minmax"
    postprocess: PostProcessConfig = field(default_factory=PostProcessConfig)

    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS
    default_pixel_spacing_mm: tuple[float, float] | None = None
    overlay_mask_color: tuple[int, int, int] = (239, 68, 68)
    overlay_mask_alpha: float = 0.42
    overlay_box_color: tuple[int, int, int] = (34, 197, 94)
    overlay_point_color: tuple[int, int, int] = (250, 204, 21)
    strict_finite: bool = False   # True: từ chối mọi ảnh có NaN/Inf; False: làm sạch NaN/Inf cục bộ, chỉ từ chối toàn bộ không hữu hạn

    def __post_init__(self) -> None:
        self.preprocess_mode = str(self.preprocess_mode).lower().strip()
        if self.preprocess_mode not in ("raw", "preprocessed"):
            raise ValueError("preprocess_mode phải là 'raw' hoặc 'preprocessed'.")
        if self.max_image_pixels <= 0:
            raise ValueError("max_image_pixels phải > 0.")
        if self.default_pixel_spacing_mm is not None:
            self.default_pixel_spacing_mm = validate_pixel_spacing_mm(self.default_pixel_spacing_mm)

    def to_pipeline_config(self) -> PipelineConfig:
        is_raw = self.preprocess_mode == "raw"
        return PipelineConfig(
            use_skull_crop=is_raw,
            use_clahe=is_raw,
            detection_threshold=float(self.detection_threshold),
            no_tumor_class=int(self.no_tumor_class),
            class_names=tuple(self.class_names),
            auto_prompt_mode=str(self.auto_prompt_mode),
            prompt_mode=str(self.prompt_mode),
            box_padding=float(self.box_padding),
            mask_threshold=float(self.mask_threshold),
            use_fp16=bool(self.use_fp16),
            enable_embedding_cache=bool(self.enable_embedding_cache),
            cache_max_size=int(self.cache_max_size),
            cache_on_cpu=bool(self.cache_on_cpu),
            merge_lora_weights=bool(self.merge_lora_weights),
            postprocess=self.postprocess,
            vit_interpolation=int(self.vit_interpolation),
            sam_norm_mode=str(self.sam_norm_mode),
        )

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/default.yaml") -> "InferenceConfig":
        """Đọc cấu hình suy luận từ tệp YAML (ví dụ `configs/default.yaml`)."""
        raw = load_yaml_config(path)
        pipe = raw.get("pipeline") if isinstance(raw.get("pipeline"), Mapping) else {}
        app_sec = raw.get("app") if isinstance(raw.get("app"), Mapping) else {}
        labels_sec = raw.get("labels") if isinstance(raw.get("labels"), Mapping) else {}
        post_sec = pipe.get("postprocess") if isinstance(pipe.get("postprocess"), Mapping) else {}

        class_names: tuple[str, ...] = ("No Tumor", "Glioma", "Meningioma", "Pituitary")
        if labels_sec:
            try:
                ordered = sorted(((int(k), str(v)) for k, v in labels_sec.items()), key=lambda kv: kv[0])
                if ordered:
                    class_names = tuple(v for _, v in ordered)
            except (TypeError, ValueError):
                pass

        use_raw = bool(pipe.get("use_skull_crop", True) or pipe.get("use_clahe", True))
        preprocess_mode = str(app_sec.get("preprocess_mode", "raw" if use_raw else "preprocessed"))

        post_cfg = PostProcessConfig(
            enabled=bool(post_sec.get("enabled", True)),
            opening_kernel=int(post_sec.get("opening_kernel", 5)),
            closing_kernel=int(post_sec.get("closing_kernel", 5)),
            fill_holes=bool(post_sec.get("fill_holes", True)),
            min_area_px=int(post_sec.get("min_area_px", 32)),
            keep_largest_only=bool(post_sec.get("keep_largest_only", True)),
            min_component_ratio=float(post_sec.get("min_component_ratio", 0.15)),
        )

        return cls(
            preprocess_mode=preprocess_mode,
            detection_threshold=float(pipe.get("detection_threshold", 0.35)),
            class_names=class_names,
            auto_prompt_mode=str(pipe.get("auto_prompt_mode", "auto")),
            prompt_mode=str(pipe.get("prompt_mode", "hybrid")),
            box_padding=float(pipe.get("box_padding", 0.0)),
            mask_threshold=float(pipe.get("mask_threshold", 0.50)),
            use_fp16=bool(pipe.get("use_fp16", True)),
            enable_embedding_cache=bool(pipe.get("enable_embedding_cache", True)),
            cache_max_size=int(pipe.get("cache_max_size", 64)),
            cache_on_cpu=bool(pipe.get("cache_on_cpu", False)),
            merge_lora_weights=bool(pipe.get("merge_lora_weights", False)),
            sam_norm_mode=str(pipe.get("sam_norm_mode", "minmax")),
            postprocess=post_cfg,
            max_image_pixels=int(app_sec.get("max_image_pixels", DEFAULT_MAX_IMAGE_PIXELS)),
            default_pixel_spacing_mm=validate_pixel_spacing_mm(app_sec.get("default_pixel_spacing_mm", None)),
        )


def sanitize_image_to_rgb(
    image: Any,
    *,
    input_color: str = "rgb",
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    strict_finite: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Xác thực và chuẩn hóa an toàn mọi mảng ảnh đầu vào về RGB `uint8` hình `(H, W, 3)`.

    Hỗ trợ:
      - Ảnh 2D xám `(H, W)`, ảnh 1 kênh `(H, W, 1)`, RGB/BGR `(H, W, 3)`, RGBA/BGRA `(H, W, 4)`.
      - Kiểu dữ liệu `uint8`, `uint16`, `int16`, `int32`, `float16`, `float32`, `float64`, `bool`.
      - Khử/kiểm tra `NaN` và `±Inf` an toàn mà không phát sinh `RuntimeWarning`.

    Returns:
        `(rgb_u8, warnings)`
    """
    color_mode = str(input_color).lower().strip()
    if color_mode not in ("rgb", "bgr"):
        raise InferenceInputError(
            "INVALID_COLOR_MODE",
            f"input_color phải là 'rgb' hoặc 'bgr', nhận được {input_color!r}.",
        )

    if image is None:
        raise InferenceInputError("CORRUPT_IMAGE", "Ảnh đầu vào là None.")

    # Hỗ trợ PIL.Image mà không ép phụ thuộc cứng ở đầu tệp
    if not isinstance(image, np.ndarray) and hasattr(image, "convert") and hasattr(image, "size"):
        try:
            image = np.asarray(image)
        except Exception as exc:
            raise InferenceInputError("CORRUPT_IMAGE", f"Không thể chuyển đổi đối tượng ảnh sang mảng: {exc}") from exc

    try:
        arr = np.asarray(image)
    except Exception as exc:
        raise InferenceInputError("CORRUPT_IMAGE", f"Đầu vào không phải mảng ảnh hợp lệ: {exc}") from exc

    if arr.dtype == np.object_ or np.issubdtype(arr.dtype, np.str_) or np.issubdtype(arr.dtype, np.bytes_):
        raise InferenceInputError(
            "CORRUPT_IMAGE",
            f"Kiểu dữ liệu mảng ảnh không hợp lệ: dtype={arr.dtype}.",
        )

    if arr.ndim not in (2, 3):
        raise InferenceInputError(
            "INVALID_DIMENSIONS",
            f"Ảnh phải có 2 hoặc 3 chiều (H, W[, C]), nhận được shape={arr.shape}.",
            {"shape": list(arr.shape)},
        )

    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h <= 0 or w <= 0:
        raise InferenceInputError(
            "INVALID_DIMENSIONS",
            f"Kích thước ảnh rỗng hoặc âm: shape={arr.shape}.",
            {"shape": list(arr.shape)},
        )

    n_pixels = h * w
    if n_pixels > int(max_image_pixels):
        raise InferenceInputError(
            "IMAGE_TOO_LARGE",
            f"Ảnh vượt quá giới hạn an toàn {max_image_pixels:,} điểm ảnh (nhận được {w}x{h} = {n_pixels:,} px).",
            {"height": h, "width": w, "pixels": n_pixels, "max_image_pixels": int(max_image_pixels)},
        )

    if arr.ndim == 3 and arr.shape[2] not in (1, 3, 4):
        raise InferenceInputError(
            "INVALID_CHANNELS",
            f"Số kênh màu không hỗ trợ: {arr.shape[2]} (chỉ hỗ trợ 1, 3 hoặc 4 kênh).",
            {"shape": list(arr.shape), "channels": int(arr.shape[2])},
        )

    warnings: list[str] = []

    if arr.dtype == np.uint8:
        arr_u8 = np.ascontiguousarray(arr)
    elif arr.dtype == np.bool_:
        arr_u8 = (arr.astype(np.uint8) * 255)
    else:
        f = arr.astype(np.float32, copy=True)
        finite_mask = np.isfinite(f)
        if not finite_mask.all():
            n_bad = int((~finite_mask).sum())
            if strict_finite or not finite_mask.any():
                raise InferenceInputError(
                    "NON_FINITE_IMAGE",
                    f"Ảnh chứa {n_bad:,} điểm ảnh không hữu hạn (NaN/Inf).",
                    {"non_finite_count": n_bad, "total_values": int(f.size)},
                )
            finite_vals = f[finite_mask]
            f_min = float(finite_vals.min())
            f_max = float(finite_vals.max())
            f = np.where(np.isnan(f), f_min, f)
            f = np.where(np.isposinf(f), f_max, f)
            f = np.where(np.isneginf(f), f_min, f)
            warnings.append(f"Đã tự động làm sạch {n_bad} điểm ảnh NaN/Inf về miền hữu hạn [{f_min:.3g}, {f_max:.3g}].")

        mn = float(f.min())
        mx = float(f.max())
        if np.issubdtype(arr.dtype, np.floating) and mn >= 0.0 and mx <= 1.0:
            arr_u8 = np.clip(np.rint(f * 255.0), 0.0, 255.0).astype(np.uint8)
        elif np.issubdtype(arr.dtype, np.floating) and mn >= 0.0 and mx <= 255.0:
            arr_u8 = np.clip(np.rint(f), 0.0, 255.0).astype(np.uint8)
        elif mx > mn:
            scaled = (f - mn) / (mx - mn) * 255.0
            arr_u8 = np.clip(np.rint(scaled), 0.0, 255.0).astype(np.uint8)
        else:
            arr_u8 = np.zeros(arr.shape, dtype=np.uint8)
            warnings.append("Ảnh đầu vào có cường độ đồng nhất (min == max); chuẩn hóa về nền 0.")

    if arr_u8.ndim == 2:
        rgb = cv2.cvtColor(arr_u8, cv2.COLOR_GRAY2RGB)
    elif arr_u8.shape[2] == 1:
        rgb = cv2.cvtColor(arr_u8[:, :, 0], cv2.COLOR_GRAY2RGB)
    elif arr_u8.shape[2] == 4:
        code = cv2.COLOR_BGRA2RGB if color_mode == "bgr" else cv2.COLOR_RGBA2RGB
        rgb = cv2.cvtColor(arr_u8, code)
    else:
        rgb = cv2.cvtColor(arr_u8, cv2.COLOR_BGR2RGB) if color_mode == "bgr" else arr_u8.copy()

    return np.ascontiguousarray(rgb), warnings


def load_image_from_path(
    path: str | Path,
    *,
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    strict_finite: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Đọc tệp ảnh MRI từ đường dẫn (hỗ trợ đầy đủ đường dẫn Unicode trên Windows, ảnh 16-bit và RGBA)."""
    p = Path(path)
    if not p.exists():
        raise InferenceInputError("FILE_NOT_FOUND", f"Không tìm thấy tệp ảnh: {p}", {"path": str(p)})
    if not p.is_file():
        raise InferenceInputError("CORRUPT_IMAGE", f"Đường dẫn không phải tệp tin hợp lệ: {p}", {"path": str(p)})

    ext = p.suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        raise InferenceInputError(
            "UNSUPPORTED_FORMAT",
            f"Định dạng tệp '{ext or '(không có đuôi)'}' không được hỗ trợ. "
            f"Chỉ chấp nhận: {', '.join(sorted(SUPPORTED_IMAGE_EXTENSIONS))}.",
            {"path": str(p), "extension": ext},
        )

    try:
        file_size = p.stat().st_size
    except OSError as exc:
        raise InferenceInputError("CORRUPT_IMAGE", f"Không đọc được thông tin tệp '{p}': {exc}", {"path": str(p)}) from exc

    if file_size <= 0:
        raise InferenceInputError("CORRUPT_IMAGE", f"Tệp ảnh rỗng (0 byte): {p}", {"path": str(p)})

    try:
        buf = np.fromfile(str(p), dtype=np.uint8)
    except OSError as exc:
        raise InferenceInputError("CORRUPT_IMAGE", f"Lỗi đọc tệp ảnh '{p}': {exc}", {"path": str(p)}) from exc

    if buf.size == 0:
        raise InferenceInputError("CORRUPT_IMAGE", f"Tệp ảnh không có dữ liệu: {p}", {"path": str(p)})

    decoded = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise InferenceInputError(
            "CORRUPT_IMAGE",
            f"Không thể giải mã ảnh (tệp hỏng hoặc sai nội dung định dạng ảnh): {p}",
            {"path": str(p)},
        )

    return sanitize_image_to_rgb(
        decoded,
        input_color="bgr",
        max_image_pixels=max_image_pixels,
        strict_finite=strict_finite,
    )


def render_overlay_rgb(
    original_rgb: np.ndarray,
    mask_orig: np.ndarray,
    box_orig: Sequence[float] | np.ndarray | None = None,
    point_coords_orig: np.ndarray | Sequence[Sequence[float]] | None = None,
    point_labels: np.ndarray | Sequence[int] | None = None,
    *,
    mask_color: tuple[int, int, int] = (239, 68, 68),
    mask_alpha: float = 0.42,
    box_color: tuple[int, int, int] = (34, 197, 94),
    point_color: tuple[int, int, int] = (250, 204, 21),
    draw_contour: bool = True,
) -> np.ndarray:
    """Tạo ảnh Khung 2 (Overlay): chồng mặt nạ khối u, đường viền và khung Bounding Box lên ảnh MRI gốc.

    Tối ưu bộ nhớ cho ảnh độ phân giải cao (ví dụ 4096×4096): chỉ pha trộn các điểm ảnh nằm trong mask.
    """
    out = np.ascontiguousarray(original_rgb, dtype=np.uint8).copy()
    h, w = out.shape[:2]
    m = np.asarray(mask_orig) > 0
    if m.shape != (h, w):
        raise ValueError(f"Kích thước mask {m.shape} không khớp ảnh gốc {(h, w)}.")

    alpha = float(np.clip(mask_alpha, 0.0, 1.0))
    thickness = max(1, min(6, int(round(min(h, w) / 220.0))))

    if m.any():
        col = np.asarray(mask_color, dtype=np.float32)
        blended = (1.0 - alpha) * out[m].astype(np.float32) + alpha * col
        out[m] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
        if draw_contour and min(h, w) >= 4:
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cv2.drawContours(out, contours, -1, tuple(int(c) for c in mask_color), max(1, thickness))

    if box_orig is not None and len(box_orig) == 4:
        bx0, by0, bx1, by1 = [float(v) for v in box_orig]
        x0 = int(np.clip(round(min(bx0, bx1)), 0, max(w - 1, 0)))
        y0 = int(np.clip(round(min(by0, by1)), 0, max(h - 1, 0)))
        x1 = int(np.clip(round(max(bx0, bx1)), 0, max(w - 1, 0)))
        y1 = int(np.clip(round(max(by0, by1)), 0, max(h - 1, 0)))
        cv2.rectangle(out, (x0, y0), (x1, y1), tuple(int(c) for c in box_color), thickness)

    if point_coords_orig is not None and point_labels is not None and min(h, w) >= 8:
        pts = np.asarray(point_coords_orig, dtype=np.float32).reshape(-1, 2)
        lbls = np.asarray(point_labels, dtype=np.int64).reshape(-1)
        radius = max(2, min(10, int(round(min(h, w) / 90.0))))
        for (px, py), lbl in zip(pts, lbls):
            xi = int(np.clip(round(float(px)), 0, w - 1))
            yi = int(np.clip(round(float(py)), 0, h - 1))
            pt_col = tuple(int(c) for c in point_color) if int(lbl) == 1 else (239, 68, 68)
            cv2.circle(out, (xi, yi), radius, pt_col, -1)
            cv2.circle(out, (xi, yi), radius, (15, 23, 42), max(1, thickness // 2))

    return out


@dataclass
class InferenceResult:
    """Đầu ra chuẩn hóa cho giao diện 3 khung (chỉ chế độ tự động)."""

    # Khung 1 & Khung 2
    original_rgb: np.ndarray
    overlay_rgb: np.ndarray
    mask_orig: np.ndarray

    # Khung 3 — Phân loại & Diện tích
    has_tumor: bool
    early_exit: bool
    tumor_prob: float
    pred_class: int
    pred_label: str
    class_probs: dict[str, float]
    class_probs_list: list[float]
    area: TumorAreaResult

    # Metadata định vị & hiệu năng
    orig_shape: tuple[int, int]
    crop_box: tuple[int, int, int, int]
    crop_fallback: bool
    prompt_mode_used: str | None
    box_orig: list[float] | None
    point_coords_orig: list[list[float]] | None
    point_labels: list[int] | None

    cache_hit: bool
    fp16_active: bool
    latency_ms: float
    timings_ms: dict[str, float]

    # Ngữ cảnh vận hành & cảnh báo
    status_message: str
    warnings: list[str] = field(default_factory=list)
    preset_name: str | None = None
    medsam_weight_source: str = "medsam_lora"
    disclaimer: str = CLINICAL_DISCLAIMER
    heatmap_orig: np.ndarray | None = None

    def prepend_warnings(self, extra_warnings: Sequence[str]) -> None:
        """Chèn thêm cảnh báo ở giai đoạn đọc tệp vào đầu danh sách cảnh báo kết quả."""
        if extra_warnings:
            self.warnings = list(extra_warnings) + list(self.warnings)

    def class_prob_map(self) -> dict[str, float]:
        """Trả bản sao ánh xạ tên lớp -> xác suất để không rò container nội bộ."""
        return {str(k): float(v) for k, v in self.class_probs.items()}

    def timing_breakdown(self) -> dict[str, float]:
        """Trả bản sao thời gian từng công đoạn (ms)."""
        return {str(k): float(v) for k, v in self.timings_ms.items()}

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "has_tumor": bool(self.has_tumor),
            "early_exit": bool(self.early_exit),
            "tumor_prob": round(float(self.tumor_prob), 6),
            "pred_class": int(self.pred_class),
            "pred_label": str(self.pred_label),
            "class_probs": {str(k): round(float(v), 6) for k, v in self.class_probs.items()},
            "area": self.area.to_dict(),
            "orig_shape": [int(self.orig_shape[0]), int(self.orig_shape[1])],
            "crop_box": [int(v) for v in self.crop_box],
            "crop_fallback": bool(self.crop_fallback),
            "prompt_mode_used": self.prompt_mode_used,
            "box_orig": [round(float(v), 2) for v in self.box_orig] if self.box_orig is not None else None,
            "point_coords_orig": (
                [[round(float(x), 2), round(float(y), 2)] for x, y in self.point_coords_orig]
                if self.point_coords_orig is not None
                else None
            ),
            "cache_hit": bool(self.cache_hit),
            "fp16_active": bool(self.fp16_active),
            "latency_ms": round(float(self.latency_ms), 3),
            "timings_ms": {str(k): round(float(v), 3) for k, v in self.timings_ms.items()},
            "status_message": str(self.status_message),
            "warnings": list(self.warnings),
            "preset_name": self.preset_name,
            "medsam_weight_source": str(self.medsam_weight_source),
            "disclaimer": str(self.disclaimer),
        }


@dataclass
class InferenceResponse:
    """Bọc kết quả an toàn (không ném ngoại lệ đầu vào) giúp giao diện hiển thị lỗi gọn gàng."""

    ok: bool
    result: InferenceResult | None = None
    error_code: str | None = None
    error_message: str | None = None
    error_details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        if self.ok and self.result is not None:
            return {"ok": True, "result": self.result.to_summary_dict(), "error_code": None, "error_message": None}
        return {
            "ok": False,
            "result": None,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "error_details": self.error_details,
        }


class AutoInferenceService:
    """Dịch vụ suy luận chế độ tự động (Auto-Only Mode), an toàn đa luồng, sẵn sàng cho UI 3 khung."""

    def __init__(
        self,
        pipeline: BrainTumorCascadedPipeline,
        config: InferenceConfig | None = None,
        *,
        preset_name: str | None = None,
        medsam_weight_source: str = "medsam_lora",
    ):
        self.pipeline = pipeline
        self.config = config or InferenceConfig(
            preprocess_mode="raw" if (pipeline.config.use_skull_crop or pipeline.config.use_clahe) else "preprocessed",
            detection_threshold=pipeline.config.detection_threshold,
            no_tumor_class=pipeline.config.no_tumor_class,
            class_names=pipeline.config.class_names,
            auto_prompt_mode=pipeline.config.auto_prompt_mode,
            prompt_mode=pipeline.config.prompt_mode,
            box_padding=pipeline.config.box_padding,
            mask_threshold=pipeline.config.mask_threshold,
            use_fp16=pipeline.config.use_fp16,
            enable_embedding_cache=pipeline.config.enable_embedding_cache,
            cache_max_size=pipeline.config.cache_max_size,
            cache_on_cpu=pipeline.config.cache_on_cpu,
            merge_lora_weights=pipeline.config.merge_lora_weights,
            vit_interpolation=pipeline.config.vit_interpolation,
            sam_norm_mode=pipeline.config.sam_norm_mode,
            postprocess=pipeline.config.postprocess,
        )
        self.preset_name = preset_name
        self.medsam_weight_source = str(medsam_weight_source)
        self._lock = threading.RLock()

    @classmethod
    def from_checkpoints(
        cls,
        vit_ckpt: str | Path,
        medsam_base_ckpt: str | Path = "checkpoints/medsam_vit_b.pth",
        medsam_lora_ckpt: str | Path | None = None,
        *,
        config: InferenceConfig | None = None,
        num_classes: int = 4,
        vit_lora_r: int = 8,
        vit_lora_alpha: int = 16,
        use_box_head: bool = True,
        medsam_lora_r: int = 8,
        medsam_lora_alpha: float = 16.0,
        device: str | torch.device | None = None,
        verify_medsam_md5: bool = True,
        local_files_only: bool = False,
        preset_name: str | None = None,
    ) -> "AutoInferenceService":
        """Khởi tạo dịch vụ từ các tệp checkpoint thực tế trên đĩa."""
        cfg = config or InferenceConfig()
        pipe = BrainTumorCascadedPipeline.from_checkpoints(
            vit_ckpt=vit_ckpt,
            medsam_base_ckpt=medsam_base_ckpt,
            medsam_lora_ckpt=medsam_lora_ckpt,
            num_classes=num_classes,
            vit_lora_r=vit_lora_r,
            vit_lora_alpha=vit_lora_alpha,
            use_box_head=use_box_head,
            medsam_lora_r=medsam_lora_r,
            medsam_lora_alpha=medsam_lora_alpha,
            config=cfg.to_pipeline_config(),
            device=device,
            verify_medsam_md5=verify_medsam_md5,
            local_files_only=local_files_only,
        )
        weight_source = "medsam_lora" if medsam_lora_ckpt is not None else "medsam_base_fallback"
        return cls(pipeline=pipe, config=cfg, preset_name=preset_name, medsam_weight_source=weight_source)

    @classmethod
    def from_preset(
        cls,
        preset_name: str = "brisc2025",
        *,
        root: str | Path = ".",
        vit_ckpt: str | Path | None = None,
        medsam_base_ckpt: str | Path | None = None,
        medsam_lora_ckpt: str | Path | None = None,
        preprocess_mode: str | None = None,
        detection_threshold: float | None = None,
        prompt_mode: str | None = None,
        device: str | torch.device | None = None,
        verify_medsam_md5: bool = False,
        local_files_only: bool = False,
    ) -> "AutoInferenceService":
        """Khởi tạo nhanh dịch vụ theo bộ cấu hình chuẩn (`brisc2025`, `indk214`, `navoneel`, `brats2020`)."""
        key = str(preset_name).lower().strip()
        if key not in DATASET_PRESETS:
            raise ValueError(f"Preset không hợp lệ: {preset_name!r}. Chọn một trong {sorted(DATASET_PRESETS)}.")
        spec = DATASET_PRESETS[key]
        base_dir = Path(root)

        def _resolve(override: str | Path | None, default_rel: str | None) -> Path | None:
            raw = override if override is not None else default_rel
            if raw is None:
                return None
            p = Path(raw)
            return p if p.is_absolute() else (base_dir / p)

        v_path = _resolve(vit_ckpt, spec["vit_ckpt"])
        mb_path = _resolve(medsam_base_ckpt, spec["medsam_base_ckpt"])
        ml_path = _resolve(medsam_lora_ckpt, spec["medsam_lora_ckpt"])
        if ml_path is None and medsam_lora_ckpt is None:
            ml_path = resolve_preset_medsam_lora_ckpt(key, root=base_dir)
        if v_path is None or mb_path is None:
            raise ValueError("Preset phải định nghĩa đầy đủ vit_ckpt và medsam_base_ckpt.")

        cfg = InferenceConfig(
            preprocess_mode=preprocess_mode or spec["default_preprocess_mode"],
            detection_threshold=float(spec["detection_threshold"] if detection_threshold is None else detection_threshold),
            class_names=tuple(spec["class_names"]),
            auto_prompt_mode=str(spec["auto_prompt_mode"]),
            prompt_mode=str(spec["prompt_mode"] if prompt_mode is None else prompt_mode),
            box_padding=float(spec["box_padding"]),
            mask_threshold=float(spec["mask_threshold"]),
            vit_interpolation=int(spec["vit_interpolation"]),
            sam_norm_mode=str(spec["sam_norm_mode"]),
            default_pixel_spacing_mm=spec["default_pixel_spacing_mm"],
        )
        return cls.from_checkpoints(
            vit_ckpt=v_path,
            medsam_base_ckpt=mb_path,
            medsam_lora_ckpt=ml_path,
            config=cfg,
            num_classes=int(spec["num_classes"]),
            use_box_head=bool(spec["use_box_head"]),
            device=device,
            verify_medsam_md5=verify_medsam_md5,
            local_files_only=local_files_only,
            preset_name=key,
        )

    @property
    def device(self) -> torch.device:
        return self.pipeline.device

    def cache_stats(self) -> dict[str, Any]:
        return self.pipeline.cache_stats()

    def clear_cache(self) -> None:
        with self._lock:
            self.pipeline.clear_cache()

    def _build_class_prob_map(self, probs_list: Sequence[float]) -> dict[str, float]:
        n = len(probs_list)
        if n == 2:
            names = (
                self.config.class_names[:2]
                if len(self.config.class_names) == 2
                else ("No Tumor", "Tumor")
            )
            return {names[i]: float(probs_list[i]) for i in range(2)}
        out: dict[str, float] = {}
        for i, p in enumerate(probs_list):
            lbl = self.config.class_names[i] if i < len(self.config.class_names) else f"class_{i}"
            out[lbl] = float(p)
        return out

    def predict_image(
        self,
        image: Any,
        *,
        input_color: str = "rgb",
        pixel_spacing_mm: float | Sequence[float] | None = None,
        preprocess_mode: str | None = None,
        detection_threshold: float | None = None,
        mask_threshold: float | None = None,
        image_key: str | None = None,
        bypass_cache: bool = False,
        return_heatmap: bool = False,
    ) -> InferenceResult:
        """Chạy suy luận tự động End-to-End trên 1 lát cắt MRI dạng mảng ảnh (chỉ Auto Mode)."""
        t_start = time.perf_counter()

        # 1. Xác thực pixel_spacing_mm trước khi chạy mô hình
        effective_spacing = self.config.default_pixel_spacing_mm if pixel_spacing_mm is None else pixel_spacing_mm
        try:
            validated_spacing = validate_pixel_spacing_mm(effective_spacing)
        except ValueError as exc:
            raise InferenceInputError("INVALID_SPACING", str(exc), {"pixel_spacing_mm": repr(effective_spacing)}) from exc

        if preprocess_mode is not None:
            mode_clean = str(preprocess_mode).lower().strip()
            if mode_clean not in ("raw", "preprocessed"):
                raise InferenceInputError(
                    "INVALID_PREPROCESS_MODE",
                    f"preprocess_mode phải là 'raw' hoặc 'preprocessed', nhận được {preprocess_mode!r}.",
                )
        else:
            mode_clean = self.config.preprocess_mode

        # 2. Xác thực & chuẩn hóa ảnh gốc về RGB uint8 (Khung 1)
        original_rgb, warnings = sanitize_image_to_rgb(
            image,
            input_color=input_color,
            max_image_pixels=self.config.max_image_pixels,
            strict_finite=self.config.strict_finite,
        )
        h, w = original_rgb.shape[:2]

        want_raw_pre = mode_clean == "raw"
        if want_raw_pre and min(h, w) < MIN_PREPROCESS_SIDE:
            want_raw_pre = False
            warnings.append(
                f"Ảnh có kích thước rất nhỏ ({w}x{h} < {MIN_PREPROCESS_SIDE}px): "
                "tự động bỏ qua cắt sọ & CLAHE để bảo toàn toàn bộ lát cắt."
            )

        # 3. Thực thi pipeline tự động trong vùng khóa an toàn đa luồng
        with self._lock:
            with self.pipeline.runtime_options(use_skull_crop=want_raw_pre, use_clahe=want_raw_pre):
                pipe_res: PipelineResult = self.pipeline.predict(
                    original_rgb,
                    input_color="rgb",
                    image_key=image_key,
                    detection_threshold=detection_threshold,
                    mask_threshold=mask_threshold,
                    bypass_cache=bypass_cache,
                    return_heatmap=bool(return_heatmap),
                    prompt_override=None,  # Bắt buộc chế độ tự động (Auto-Only)
                )

        # 4. Tính diện tích khối u (px & mm² nếu có hiệu chuẩn)
        mask_orig = np.asarray(pipe_res.final_mask_orig, dtype=bool)
        if pipe_res.early_exit:
            mask_orig = np.zeros((h, w), dtype=bool)
        area_res = compute_tumor_area(mask_orig, pixel_spacing_mm=validated_spacing)

        # Chiếu bản đồ nhiệt LayerCAM/Attention thật về kích thước ảnh gốc (nếu được yêu cầu)
        heatmap_orig: np.ndarray | None = None
        if return_heatmap and not pipe_res.early_exit and pipe_res.fused_heatmap_1024 is not None:
            try:
                hm_src = np.asarray(pipe_res.fused_heatmap_1024, dtype=np.float32)
                if hm_src.ndim == 2 and hm_src.size > 0 and np.isfinite(hm_src).any():
                    hm_clean = np.nan_to_num(hm_src, nan=0.0, posinf=1.0, neginf=0.0)
                    hm_min = float(hm_clean.min())
                    hm_max = float(hm_clean.max())
                    if hm_max - hm_min > 1e-6:
                        hm_norm = (hm_clean - hm_min) / (hm_max - hm_min)
                    else:
                        hm_norm = np.zeros_like(hm_clean, dtype=np.float32)
                    cx0, cy0, cx1, cy1 = [int(v) for v in pipe_res.crop_box]
                    cx0 = max(0, min(cx0, w - 1))
                    cy0 = max(0, min(cy0, h - 1))
                    cx1 = max(cx0 + 1, min(cx1, w))
                    cy1 = max(cy0 + 1, min(cy1, h))
                    crop_h, crop_w = cy1 - cy0, cx1 - cx0
                    hm_crop = cv2.resize(hm_norm, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
                    hm_full = np.zeros((h, w), dtype=np.float32)
                    hm_full[cy0:cy1, cx0:cx1] = np.clip(hm_crop, 0.0, 1.0)
                    heatmap_orig = hm_full
            except Exception as exc:
                warnings.append(f"Không thể chiếu bản đồ nhiệt LayerCAM về ảnh gốc: {exc}")

        # 5. Dựng ảnh chồng Khung 2 (Overlay = Mask + Box)
        if pipe_res.early_exit:
            overlay_rgb = original_rgb.copy()
        else:
            overlay_rgb = render_overlay_rgb(
                original_rgb,
                mask_orig,
                box_orig=pipe_res.box_orig,
                point_coords_orig=pipe_res.point_coords_orig,
                point_labels=pipe_res.point_labels,
                mask_color=self.config.overlay_mask_color,
                mask_alpha=self.config.overlay_mask_alpha,
                box_color=self.config.overlay_box_color,
                point_color=self.config.overlay_point_color,
            )

        # 6. Tổng hợp đầu ra Khung 3
        probs_list = [float(v) for v in pipe_res.class_probs]
        class_probs = self._build_class_prob_map(probs_list)
        total_latency_ms = (time.perf_counter() - t_start) * 1000.0
        timings = pipe_res.timing_breakdown()
        timings["service_total"] = total_latency_ms

        if pipe_res.early_exit:
            status_msg = (
                f"Không phát hiện khối u (Ngắt sớm — P(Tumor) = {pipe_res.tumor_prob:.1%}; "
                "bỏ qua nhánh phân vùng MedSAM-LoRA)."
            )
        else:
            status_msg = (
                f"Phát hiện vùng nghi ngờ khối u ({pipe_res.pred_label}, P(Tumor) = {pipe_res.tumor_prob:.1%}) — "
                f"Diện tích: {area_res.display_text}."
            )

        if self.medsam_weight_source == "medsam_base_fallback":
            warnings.append(
                "Đang sử dụng trọng số MedSAM gốc (medsam_vit_b.pth) do chưa có trọng số MedSAM-LoRA tinh chỉnh cục bộ cho preset này."
            )

        return InferenceResult(
            original_rgb=original_rgb,
            overlay_rgb=overlay_rgb,
            mask_orig=mask_orig,
            has_tumor=bool(pipe_res.has_tumor),
            early_exit=bool(pipe_res.early_exit),
            tumor_prob=float(pipe_res.tumor_prob),
            pred_class=int(pipe_res.pred_class),
            pred_label=str(pipe_res.pred_label),
            class_probs=class_probs,
            class_probs_list=probs_list,
            area=area_res,
            orig_shape=(h, w),
            crop_box=tuple(int(v) for v in pipe_res.crop_box),
            crop_fallback=bool(pipe_res.crop_fallback),
            prompt_mode_used=pipe_res.prompt_mode_used,
            box_orig=[float(v) for v in pipe_res.box_orig] if pipe_res.box_orig is not None else None,
            point_coords_orig=(
                [[float(x), float(y)] for x, y in pipe_res.point_coords_orig]
                if pipe_res.point_coords_orig is not None
                else None
            ),
            point_labels=[int(v) for v in pipe_res.point_labels] if pipe_res.point_labels is not None else None,
            cache_hit=bool(pipe_res.cache_hit),
            fp16_active=bool(pipe_res.fp16_active),
            latency_ms=float(total_latency_ms),
            timings_ms=timings,
            status_message=status_msg,
            warnings=warnings,
            preset_name=self.preset_name,
            medsam_weight_source=self.medsam_weight_source,
            disclaimer=CLINICAL_DISCLAIMER,
            heatmap_orig=heatmap_orig,
        )

    def predict_file(
        self,
        image_path: str | Path,
        *,
        pixel_spacing_mm: float | Sequence[float] | None = None,
        preprocess_mode: str | None = None,
        detection_threshold: float | None = None,
        mask_threshold: float | None = None,
        image_key: str | None = None,
        bypass_cache: bool = False,
        return_heatmap: bool = False,
    ) -> InferenceResult:
        """Đọc tệp ảnh MRI từ đường dẫn (hỗ trợ Unicode) và chạy suy luận tự động."""
        rgb, load_warnings = load_image_from_path(
            image_path,
            max_image_pixels=self.config.max_image_pixels,
            strict_finite=self.config.strict_finite,
        )
        res = self.predict_image(
            rgb,
            input_color="rgb",
            pixel_spacing_mm=pixel_spacing_mm,
            preprocess_mode=preprocess_mode,
            detection_threshold=detection_threshold,
            mask_threshold=mask_threshold,
            image_key=image_key,
            bypass_cache=bypass_cache,
            return_heatmap=return_heatmap,
        )
        if load_warnings:
            res.prepend_warnings(load_warnings)
        return res

    def safe_predict_image(self, image: Any, **kwargs: Any) -> InferenceResponse:
        """Biến thể không ném ngoại lệ `InferenceInputError` cho lớp giao diện."""
        try:
            return InferenceResponse(ok=True, result=self.predict_image(image, **kwargs))
        except InferenceInputError as exc:
            return InferenceResponse(
                ok=False,
                result=None,
                error_code=exc.code,
                error_message=exc.message,
                error_details=exc.details,
            )

    def safe_predict_file(self, image_path: str | Path, **kwargs: Any) -> InferenceResponse:
        """Biến thể đọc tệp không ném ngoại lệ `InferenceInputError` cho lớp giao diện."""
        try:
            return InferenceResponse(ok=True, result=self.predict_file(image_path, **kwargs))
        except InferenceInputError as exc:
            return InferenceResponse(
                ok=False,
                result=None,
                error_code=exc.code,
                error_message=exc.message,
                error_details=exc.details,
            )


def run_auto_inference(
    image_or_path: str | Path | np.ndarray,
    *,
    service: AutoInferenceService,
    pixel_spacing_mm: float | Sequence[float] | None = None,
    input_color: str = "rgb",
    preprocess_mode: str | None = None,
    detection_threshold: float | None = None,
    mask_threshold: float | None = None,
    bypass_cache: bool = False,
) -> InferenceResponse:
    """Hàm đóng gói mức mô-đun gọi suy luận chế độ tự động (nhận đường dẫn tệp hoặc mảng ảnh)."""
    if isinstance(image_or_path, (str, Path)):
        return service.safe_predict_file(
            image_or_path,
            pixel_spacing_mm=pixel_spacing_mm,
            preprocess_mode=preprocess_mode,
            detection_threshold=detection_threshold,
            mask_threshold=mask_threshold,
            bypass_cache=bypass_cache,
        )
    return service.safe_predict_image(
        image_or_path,
        input_color=input_color,
        pixel_spacing_mm=pixel_spacing_mm,
        preprocess_mode=preprocess_mode,
        detection_threshold=detection_threshold,
        mask_threshold=mask_threshold,
        bypass_cache=bypass_cache,
    )
