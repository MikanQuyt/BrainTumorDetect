"""Mô-đun tính diện tích khối u não (Tuần 7 — Nhiệm vụ Quyết, theo Kế hoạch rút gọn Tuần 4–8).

Phạm vi chuẩn theo `kehoach_rutgon.pdf`:
  * Tính diện tích mặt nạ khối u theo đơn vị điểm ảnh (`area_px`).
  * Quy đổi diện tích vật lý (`area_mm2`, đơn vị mm²) CHỈ KHI người dùng / metadata ảnh cung cấp
    `pixel_spacing_mm` hợp lệ (hỗ trợ cả khoảng cách đẳng hướng `float` lẫn dị hướng `(dy_mm, dx_mm)`).
  * Khi `pixel_spacing_mm is None` (ảnh PNG/JPG không có thông tin hiệu chuẩn DICOM/NIfTI),
    trả về `area_mm2 = None` và `is_calibrated = False` — TUYỆT ĐỐI không bịa đặt kích thước vật lý.
  * Loại trừ dứt khoát đường kính Feret, tỷ lệ Tumor-to-Brain Ratio (TBR) và chế độ tương tác
    theo phạm vi rút gọn Tuần 7.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

__all__ = [
    "TumorAreaResult",
    "validate_pixel_spacing_mm",
    "compute_tumor_area",
]


def _parse_positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} phải là số thực dương hợp lệ, nhận được {type(value).__name__}.")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} phải hữu hạn và > 0, nhận được {value!r}.")
    return val


def validate_pixel_spacing_mm(
    pixel_spacing_mm: float | Sequence[float] | None,
) -> tuple[float, float] | None:
    """Chuẩn hóa và xác thực `pixel_spacing_mm` về `(dy_mm, dx_mm)` hoặc `None` nếu chưa hiệu chuẩn.

    Args:
        pixel_spacing_mm:
            - `None`: ảnh không có metadata hiệu chuẩn (chỉ tính theo pixel).
            - `float` / `int` > 0: khoảng cách đẳng hướng `dy = dx = pixel_spacing_mm` (mm/pixel).
            - Tuple/list 2 phần tử `(dy_mm, dx_mm)` đều > 0: khoảng cách dị hướng theo trục hàng (Y) và cột (X).

    Returns:
        `(dy_mm, dx_mm)` hoặc `None`.
    """
    if pixel_spacing_mm is None:
        return None
    if isinstance(pixel_spacing_mm, (str, bytes)):
        raise ValueError(f"pixel_spacing_mm không hỗ trợ kiểu chuỗi: {pixel_spacing_mm!r}.")
    if isinstance(pixel_spacing_mm, (int, float, np.integer, np.floating)) and not isinstance(pixel_spacing_mm, bool):
        s = _parse_positive_finite(pixel_spacing_mm, "pixel_spacing_mm")
        return (s, s)
    if isinstance(pixel_spacing_mm, (tuple, list, np.ndarray)):
        seq = list(pixel_spacing_mm)
        if len(seq) != 2:
            raise ValueError(
                f"pixel_spacing_mm dạng cặp phải có đúng 2 phần tử (dy_mm, dx_mm), nhận được {len(seq)} phần tử."
            )
        dy = _parse_positive_finite(seq[0], "pixel_spacing_mm[0] (dy_mm)")
        dx = _parse_positive_finite(seq[1], "pixel_spacing_mm[1] (dx_mm)")
        return (dy, dx)
    raise ValueError(
        f"pixel_spacing_mm phải là None, số thực dương hoặc cặp (dy_mm, dx_mm); nhận được {type(pixel_spacing_mm).__name__}."
    )


def _normalize_mask_2d(mask: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"Mặt nạ đầu vào phải có 2 chiều (H, W) hoặc 1 kênh, nhận được shape={arr.shape}.")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Kích thước mặt nạ không hợp lệ (rỗng): shape={arr.shape}.")

    if arr.dtype == np.bool_:
        return arr

    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError("Mặt nạ đầu vào chứa giá trị không hữu hạn (NaN/Inf).")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.integer, np.floating)):
        raise ValueError(f"threshold phải là số thực hữu hạn, nhận được {type(threshold).__name__}.")
    thr = float(threshold)
    if not math.isfinite(thr):
        raise ValueError(f"threshold phải hữu hạn, nhận được {threshold!r}.")

    return arr > thr


@dataclass(frozen=True)
class TumorAreaResult:
    """Kết quả đo diện tích khối u theo pixel và mm² (nếu đã hiệu chuẩn)."""

    area_px: int
    area_mm2: float | None
    pixel_spacing_mm: tuple[float, float] | None
    is_calibrated: bool
    unit_label: str
    image_shape: tuple[int, int]
    display_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "area_px": int(self.area_px),
            "area_mm2": round(float(self.area_mm2), 4) if self.area_mm2 is not None else None,
            "pixel_spacing_mm": list(self.pixel_spacing_mm) if self.pixel_spacing_mm is not None else None,
            "is_calibrated": bool(self.is_calibrated),
            "unit_label": str(self.unit_label),
            "image_shape": [int(self.image_shape[0]), int(self.image_shape[1])],
            "display_text": str(self.display_text),
        }


def compute_tumor_area(
    mask: np.ndarray,
    pixel_spacing_mm: float | Sequence[float] | None = None,
    *,
    threshold: float = 0.0,
) -> TumorAreaResult:
    """Tính diện tích vùng khối u từ mặt nạ phân vùng 2D theo pixel và mm² (nếu có hiệu chuẩn).

    Args:
        mask: Mặt nạ 2D `(H, W)` (hoặc `(1, H, W)` / `(H, W, 1)`), kiểu `bool` hoặc số thực/nguyên.
        pixel_spacing_mm:
            - `None`: trả về `area_mm2 = None` (`is_calibrated = False`), không giả định kích thước vật lý.
            - `float`: khoảng cách điểm ảnh đẳng hướng (mm/px), ví dụ `1.0` cho BraTS 2020 SRI24.
            - `(dy_mm, dx_mm)`: khoảng cách điểm ảnh dị hướng theo chiều dọc và chiều ngang (mm/px).
        threshold: Ngưỡng nhị phân hóa cho mặt nạ số (mặc định `0.0`, tức `mask > 0`).

    Returns:
        `TumorAreaResult` chứa `area_px`, `area_mm2`, `pixel_spacing_mm`, `is_calibrated`, `display_text`.
    """
    mask_bool = _normalize_mask_2d(mask, threshold=threshold)
    spacing = validate_pixel_spacing_mm(pixel_spacing_mm)

    h, w = int(mask_bool.shape[0]), int(mask_bool.shape[1])
    area_px = int(mask_bool.sum())

    if spacing is None:
        area_mm2: float | None = None
        is_calibrated = False
        unit_label = "px (chưa hiệu chuẩn mm²)"
        if area_px == 0:
            display_text = "0 px (chưa hiệu chuẩn mm²)"
        else:
            display_text = f"{area_px:,} px (chưa hiệu chuẩn mm²)"
    else:
        dy_mm, dx_mm = spacing
        area_mm2 = float(area_px) * dy_mm * dx_mm
        is_calibrated = True
        unit_label = "px / mm²"
        display_text = f"{area_px:,} px ({area_mm2:,.2f} mm²)"

    return TumorAreaResult(
        area_px=area_px,
        area_mm2=area_mm2,
        pixel_spacing_mm=spacing,
        is_calibrated=is_calibrated,
        unit_label=unit_label,
        image_shape=(h, w),
        display_text=display_text,
    )
