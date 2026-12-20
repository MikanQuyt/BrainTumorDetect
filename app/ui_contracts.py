"""Shared pure-Python UI↔Backend contracts for the Week 7 Gradio 3-Panel Dashboard.

This module defines the single source of truth between:
  - Frontend UI (`app/gradio_app.py`, `app/ui_theme.py`)
  - Backend Adapter (`app/ui_adapter.py`)

Architectural constraints:
  * Strictly pure Python + NumPy (NO `gradio`, `streamlit`, or `torch` imports) so
    `tests/test_week7_backend.py::test_no_ui_framework_imports` remains permanently green.
  * Auto-Only Mode strictly enforced per `kehoach_rutgon.pdf`: no interactive prompt
    endpoints, no Feret diameter, and no Tumor-to-Brain Ratio fields.
  * Calibrated physical area (`mm²`) is populated ONLY when valid positive
    `pixel_spacing_mm = (dy_mm, dx_mm)` is supplied; otherwise `area_mm2` is strictly `None`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Protocol, Sequence, TypedDict, runtime_checkable

import numpy as np

__all__ = [
    "APP_TITLE",
    "APP_VERSION",
    "DEFAULT_BOX_COLOR_RGB",
    "DEFAULT_CLINICAL_DISCLAIMER",
    "DEFAULT_MASK_ALPHA",
    "DEFAULT_MASK_COLOR_RGB",
    "DEFAULT_POINT_COLOR_RGB",
    "DEFAULT_PRESET_NAME",
    "EMPTY_MASK_OVERLAY_NOTE",
    "NO_TUMOR_OVERLAY_NOTE",
    "PRESET_ORDER",
    "PROBABILITY_INTERPRETATION_NOTE",
    "UI_SUPPORTED_EXTENSIONS",
    "UNCALIBRATED_AREA_NOTE",
    "DemoSampleSpec",
    "GradioBackendAdapterProtocol",
    "ModelLifecycleState",
    "OverlayOptions",
    "PresetCatalogEntry",
    "UIAnalysisState",
    "UIDisplayPayload",
    "UIModelStatus",
    "UIValidationResult",
    "clip_box_to_image",
    "parse_optional_pixel_spacing",
]

APP_TITLE: str = "BrainTumorDetect — ViTSAM+LoRA MRI Research Workbench"
APP_VERSION: str = "Week 7 — Auto-Only v1.0"

DEFAULT_PRESET_NAME: str = "brisc2025"
PRESET_ORDER: tuple[str, ...] = ("brisc2025", "indk214", "navoneel", "brats2020")

# High-contrast semantic overlay colors aligned with app/inference_service.py & dark radiology UI
DEFAULT_MASK_ALPHA: float = 0.42
DEFAULT_MASK_COLOR_RGB: tuple[int, int, int] = (239, 68, 68)   # #EF4444 coral-red tumor mask
DEFAULT_BOX_COLOR_RGB: tuple[int, int, int] = (34, 197, 94)    # #22C55E emerald bounding box
DEFAULT_POINT_COLOR_RGB: tuple[int, int, int] = (250, 204, 21) # #FACC15 amber peak prompt point

UI_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)

DEFAULT_CLINICAL_DISCLAIMER: str = (
    "Công cụ chỉ phục vụ mục đích nghiên cứu học thuật và hỗ trợ sàng lọc, khoanh vùng sơ bộ trên ảnh MRI 2D; "
    "KHÔNG thay thế chẩn đoán lâm sàng của bác sĩ chuyên khoa Chẩn đoán hình ảnh."
)

PROBABILITY_INTERPRETATION_NOTE: str = (
    "Xác suất đầu ra của mô hình — không đồng nhất với xác suất chẩn đoán lâm sàng."
)
UNCALIBRATED_AREA_NOTE: str = "Chưa hiệu chuẩn Pixel Spacing (không suy diễn mm²)"
NO_TUMOR_OVERLAY_NOTE: str = (
    "Không phát hiện vùng khối u (No Tumor) — nhánh phân vùng MedSAM-LoRA đã ngắt sớm."
)
EMPTY_MASK_OVERLAY_NOTE: str = (
    "Mô hình phát hiện tín hiệu nghi ngờ nhưng mặt nạ phân vùng rỗng (0 px) sau ngưỡng hóa/hậu xử lý."
)

ModelLifecycleState = Literal["loaded", "lazy", "fallback", "error"]


def clip_box_to_image(
    box_xyxy: Sequence[float] | np.ndarray | None,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Safely clip an `[x0, y0, x1, y1]` bounding box to valid integer image bounds `[0, W-1] × [0, H-1]`.

    Rules:
      * Returns `None` if `box_xyxy` is `None`, does not have 4 values, contains `NaN`/`Inf`,
        or if `width <= 0` / `height <= 0`.
      * Automatically normalizes reversed coordinates (`x0 > x1` or `y0 > y1`).
      * Returns `None` if the box lies strictly outside the image canvas with zero intersection
        (prevents drawing a fake 1-pixel box pinned to an image edge).
      * Otherwise clips overlapping boxes (e.g. `[-50, -20, W+100, H+80]`) cleanly to
        `[0, 0, W-1, H-1]` without raising exceptions.
    """
    if box_xyxy is None or int(width) <= 0 or int(height) <= 0:
        return None
    try:
        vals = list(box_xyxy)
    except TypeError:
        return None
    if len(vals) != 4:
        return None

    coords: list[float] = []
    for v in vals:
        if isinstance(v, bool):
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fv):
            return None
        coords.append(fv)

    w = int(width)
    h = int(height)
    x0_f, x1_f = (coords[0], coords[2]) if coords[0] <= coords[2] else (coords[2], coords[0])
    y0_f, y1_f = (coords[1], coords[3]) if coords[1] <= coords[3] else (coords[3], coords[1])

    # Strictly disjoint from [0, w-1] x [0, h-1] -> no valid intersection to draw
    if x1_f < 0.0 or y1_f < 0.0 or x0_f > float(w - 1) or y0_f > float(h - 1):
        return None

    x0 = max(0, min(w - 1, int(round(x0_f))))
    y0 = max(0, min(h - 1, int(round(y0_f))))
    x1 = max(0, min(w - 1, int(round(x1_f))))
    y1 = max(0, min(h - 1, int(round(y1_f))))
    return (x0, y0, x1, y1)


def parse_optional_pixel_spacing(
    dy_mm: float | int | str | None,
    dx_mm: float | int | str | None,
) -> tuple[tuple[float, float] | None, str | None]:
    """Validate optional `(dy_mm, dx_mm)` UI calibration inputs.

    Returns:
        `(pixel_spacing_mm, error_message)`
        * `(None, None)` when both fields are empty/None (uncalibrated mode — never fabricates mm²).
        * `((dy, dx), None)` when both are finite positive numbers (> 0).
        * `(None, "<Vietnamese error message>")` if only one is filled or either is non-positive/invalid.
    """
    def _is_blank(v: Any) -> bool:
        return v is None or (isinstance(v, str) and v.strip() == "")

    dy_blank = _is_blank(dy_mm)
    dx_blank = _is_blank(dx_mm)
    if dy_blank and dx_blank:
        return None, None
    if dy_blank != dx_blank:
        return (
            None,
            "Vui lòng nhập đầy đủ cả dy (mm/px) và dx (mm/px) dương, hoặc để trống cả hai khi ảnh chưa hiệu chuẩn.",
        )

    parsed: list[float] = []
    for label, raw in (("dy (mm/px)", dy_mm), ("dx (mm/px)", dx_mm)):
        if isinstance(raw, bool):
            return None, f"Giá trị Pixel Spacing {label} không hợp lệ."
        try:
            val = float(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None, f"Giá trị Pixel Spacing {label} phải là số thực dương hợp lệ."
        if not math.isfinite(val) or val <= 0.0:
            return None, f"Giá trị Pixel Spacing {label} phải hữu hạn và lớn hơn 0 (nhận được {raw!r})."
        parsed.append(val)

    return (parsed[0], parsed[1]), None


class DemoSampleSpec(TypedDict):
    """Schema for a curated real held-out demo MRI sample exposed by `list_presets()`."""

    label: str
    path: str
    preset: str
    expected_class: str
    pixel_spacing_mm: tuple[float, float] | None


class PresetCatalogEntry(TypedDict):
    """Schema for each preset dictionary returned by `list_presets()`."""

    key: str
    label: str
    description: str
    num_classes: int
    class_names: list[str]
    default_preprocess_mode: str
    default_pixel_spacing_mm: tuple[float, float] | None
    medsam_weight_source: str
    available: bool
    samples: list[DemoSampleSpec]


@dataclass
class OverlayOptions:
    """Interactive Panel 2 visualization controls (re-rendered locally without re-running inference)."""

    mask_alpha: float = DEFAULT_MASK_ALPHA
    show_mask: bool = True
    show_box: bool = True
    show_contour: bool = True
    show_points: bool = False
    mask_color_rgb: tuple[int, int, int] = DEFAULT_MASK_COLOR_RGB
    box_color_rgb: tuple[int, int, int] = DEFAULT_BOX_COLOR_RGB
    point_color_rgb: tuple[int, int, int] = DEFAULT_POINT_COLOR_RGB

    def __post_init__(self) -> None:
        try:
            alpha = float(self.mask_alpha)
        except (TypeError, ValueError):
            alpha = DEFAULT_MASK_ALPHA
        if not math.isfinite(alpha):
            alpha = DEFAULT_MASK_ALPHA
        self.mask_alpha = max(0.0, min(1.0, alpha))
        self.show_mask = bool(self.show_mask)
        self.show_box = bool(self.show_box)
        self.show_contour = bool(self.show_contour)
        self.show_points = bool(self.show_points)


@dataclass
class UIModelStatus:
    """Live model readiness and checkpoint provenance for the Header status pill."""

    preset_name: str
    display_name: str
    state: ModelLifecycleState
    device: str
    medsam_weight_source: str
    num_classes: int
    class_names: tuple[str, ...]
    prompt_mode: str
    preprocess_mode: str
    default_pixel_spacing_mm: tuple[float, float] | None
    vit_ckpt_path: str
    medsam_base_ckpt_path: str
    medsam_lora_ckpt_path: str | None
    vit_ckpt_exists: bool
    medsam_base_ckpt_exists: bool
    medsam_lora_ckpt_exists: bool
    is_loaded_in_memory: bool
    cache_size: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    message: str = ""


@dataclass
class UIValidationResult:
    """Immediate Panel 1 file inspection result returned upon file upload/selection."""

    ok: bool
    is_empty: bool = False
    file_path: str | None = None
    filename: str = ""
    preview_rgb: np.ndarray | None = None
    width: int = 0
    height: int = 0
    channels: int = 0
    dtype_str: str = ""
    file_size_bytes: int = 0
    dimensions_label: str = ""
    warnings: list[str] = field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None


@dataclass
class UIAnalysisState:
    """Session state stored in `gr.State` for instant Panel 2 overlay re-rendering (zero re-inference)."""

    file_path: str | None
    filename: str
    preset_name: str
    original_rgb: np.ndarray
    mask_orig: np.ndarray
    has_tumor: bool
    early_exit: bool
    box_orig: tuple[float, float, float, float] | None = None
    clipped_box_orig: tuple[int, int, int, int] | None = None
    point_coords_orig: list[list[float]] | None = None
    point_labels: list[int] | None = None
    pred_label: str = ""
    tumor_prob: float = 0.0
    area_px: int = 0
    area_mm2: float | None = None
    is_calibrated: bool = False
    heatmap_orig: np.ndarray | None = None


@dataclass
class UIDisplayPayload:
    """Complete structured payload returned by `analyze_mri()` to drive all 3 panels and chrome."""

    ok: bool
    # Panel 1 & Panel 2 images
    panel1_rgb: np.ndarray | None = None
    panel2_rgb: np.ndarray | None = None
    filename: str = ""
    orig_shape: tuple[int, int] = (0, 0)  # (H, W)
    dimensions_label: str = ""

    # Panel 3 — Classification & Probability
    has_tumor: bool = False
    early_exit: bool = False
    pred_class: int = -1
    pred_label: str = ""
    tumor_prob: float = 0.0
    confidence_prob: float = 0.0
    class_probs: dict[str, float] = field(default_factory=dict)
    num_classes: int = 4
    probability_note: str = PROBABILITY_INTERPRETATION_NOTE

    # Panel 2 & Panel 3 — Segmentation & Area
    mask_is_empty: bool = True
    heatmap_available: bool = False
    area_px: int = 0
    slice_area_pct: float = 0.0
    area_mm2: float | None = None
    pixel_spacing_mm: tuple[float, float] | None = None
    is_calibrated: bool = False
    area_display_text: str = ""
    calibration_note: str = UNCALIBRATED_AREA_NOTE
    overlay_status_note: str = ""
    box_orig_clipped: tuple[int, int, int, int] | None = None

    # Runtime telemetry & provenance
    preset_name: str = DEFAULT_PRESET_NAME
    medsam_weight_source: str = "medsam_lora"
    prompt_mode_used: str | None = None
    preprocess_mode_used: str = "raw"
    latency_ms: float = 0.0
    timings_ms: dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False
    fp16_active: bool = False
    status_message: str = ""
    warnings: list[str] = field(default_factory=list)
    disclaimer: str = DEFAULT_CLINICAL_DISCLAIMER

    # Failure isolation
    error_code: str | None = None
    error_message: str | None = None

    # Updated model status pill
    model_status: UIModelStatus | None = None

    @property
    def orig_height(self) -> int:
        return int(self.orig_shape[0])

    @property
    def orig_width(self) -> int:
        return int(self.orig_shape[1])


@runtime_checkable
class GradioBackendAdapterProtocol(Protocol):
    """Exact adapter interface implemented by `app/ui_adapter.py` and consumed by `app/gradio_app.py`."""

    def get_model_status(self, preset_name: str = DEFAULT_PRESET_NAME) -> UIModelStatus:
        """Return real checkpoint availability, load state (`loaded`/`lazy`/`fallback`/`error`), and cache stats."""
        ...

    def list_presets(self) -> list[dict[str, Any]]:
        """Return the 4 real presets (`brisc2025`, `indk214`, `navoneel`, `brats2020`) and verified disk sample paths."""
        ...

    def inspect_uploaded_file(self, file_path: str | None) -> UIValidationResult:
        """Validate & decode an uploaded file immediately for Panel 1 preview (UI must clear prior Panel 2/3 state)."""
        ...

    def analyze_mri(
        self,
        file_path: str | None,
        preset_name: str = DEFAULT_PRESET_NAME,
        pixel_spacing_mm: tuple[float, float] | None = None,
        overlay_opts: OverlayOptions | None = None,
    ) -> tuple[UIDisplayPayload, UIAnalysisState | None]:
        """Run real Auto-Only inference and return `(UIDisplayPayload, UIAnalysisState | None)` with failure isolation."""
        ...

    def rerender_overlay(
        self,
        state: UIAnalysisState | None,
        overlay_opts: OverlayOptions | None = None,
    ) -> np.ndarray | None:
        """Re-render Panel 2 overlay from cached `UIAnalysisState` without re-running model inference."""
        ...

    def clip_box_to_image(
        self,
        box_xyxy: Sequence[float] | np.ndarray | None,
        width: int,
        height: int,
    ) -> tuple[int, int, int, int] | None:
        """Clip `[x0, y0, x1, y1]` safely into `[0, width-1] × [0, height-1]` (or `None` if disjoint/invalid)."""
        ...
