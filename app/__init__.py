"""Gói backend suy luận chế độ tự động và tính diện tích khối u cho Tuần 7 (Quyết).

Phạm vi công khai (sẵn sàng để giao diện 3 khung Gradio/Streamlit gọi trực tiếp):
  * `AutoInferenceService`, `InferenceConfig`, `InferenceResult`, `InferenceResponse`, `InferenceInputError`
  * `DATASET_PRESETS`, `CLINICAL_DISCLAIMER`, `run_auto_inference`, `render_overlay_rgb`
  * `TumorAreaResult`, `compute_tumor_area`, `validate_pixel_spacing_mm`
"""
from app.inference_service import (
    CLINICAL_DISCLAIMER,
    DATASET_PRESETS,
    SUPPORTED_IMAGE_EXTENSIONS,
    AutoInferenceService,
    InferenceConfig,
    InferenceInputError,
    InferenceResponse,
    InferenceResult,
    load_image_from_path,
    render_overlay_rgb,
    resolve_preset_medsam_lora_ckpt,
    run_auto_inference,
    sanitize_image_to_rgb,
)
from app.tumor_area import TumorAreaResult, compute_tumor_area, validate_pixel_spacing_mm

__all__ = [
    "CLINICAL_DISCLAIMER",
    "DATASET_PRESETS",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "AutoInferenceService",
    "InferenceConfig",
    "InferenceInputError",
    "InferenceResponse",
    "InferenceResult",
    "TumorAreaResult",
    "compute_tumor_area",
    "load_image_from_path",
    "render_overlay_rgb",
    "resolve_preset_medsam_lora_ckpt",
    "run_auto_inference",
    "sanitize_image_to_rgb",
    "validate_pixel_spacing_mm",
]
