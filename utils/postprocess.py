"""Hậu xử lý hình thái học (Morphological Post-Processing) và ánh xạ ngược tọa độ cho pipeline phân vùng."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

__all__ = [
    "PostProcessConfig",
    "morphological_postprocess",
    "map_mask_to_original",
    "map_prob_to_original",
    "map_box_to_original",
    "map_points_to_original",
]


@dataclass
class PostProcessConfig:
    """Cấu hình hậu xử lý hình thái học cho mặt nạ phân vùng khối u não."""

    enabled: bool = True
    opening_kernel: int = 5
    closing_kernel: int = 5
    fill_holes: bool = True
    min_area_px: int = 32
    keep_largest_only: bool = True
    min_component_ratio: float = 0.15


def _ellipse_kernel(size: int) -> np.ndarray | None:
    k = int(size)
    if k <= 1:
        return None
    if k % 2 == 0:
        k += 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def morphological_postprocess(
    mask: np.ndarray,
    config: PostProcessConfig | None = None,
    prompt_box: tuple[float, float, float, float] | list[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Áp dụng hậu xử lý hình thái học: Opening -> Closing -> Fill Holes -> Lọc thành phần liên thông.

    Args:
        mask: mặt nạ nhị phân `(H, W)` (`bool` hoặc `uint8`).
        config: cấu hình hậu xử lý; dùng `PostProcessConfig()` mặc định nếu `None`.
        prompt_box: hộp `[x0, y0, x1, y1]` trong cùng hệ tọa độ với `mask` để ưu tiên thành phần
                    nằm trong vùng khối u khi có nhiều mảnh rời rạc.

    Returns:
        Mặt nạ `np.ndarray` kiểu `bool` kích thước `(H, W)`.
    """
    cfg = config or PostProcessConfig()
    m = np.asarray(mask) > 0
    if not cfg.enabled or not m.any():
        return m.astype(bool)

    work = m.astype(np.uint8)

    # 1. Opening: khử đốm nhiễu rời rạc ngoài khối u (bảo toàn nếu khối u rất nhỏ bị xóa sạch)
    k_open = _ellipse_kernel(cfg.opening_kernel)
    if k_open is not None:
        opened = cv2.morphologyEx(work, cv2.MORPH_OPEN, k_open)
        if opened.any():
            work = opened

    # 2. Closing: làm mượt biên và khép các khe hở nhỏ dọc bờ khối u
    k_close = _ellipse_kernel(cfg.closing_kernel)
    if k_close is not None:
        work = cv2.morphologyEx(work, cv2.MORPH_CLOSE, k_close)

    # 3. Fill Holes: lấp lỗ hoại tử / hốc rỗng bên trong khối u
    if cfg.fill_holes:
        work = ndimage.binary_fill_holes(work > 0).astype(np.uint8)

    # 4. Connected Component Filtering: lọc nhiễu rời rạc theo diện tích và giao với prompt_box
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(work, connectivity=8)
    if n_labels <= 1:
        return work > 0

    h, w = work.shape
    box_mask = None
    if prompt_box is not None and len(prompt_box) == 4:
        bx0 = int(np.clip(np.floor(float(prompt_box[0])), 0, w))
        by0 = int(np.clip(np.floor(float(prompt_box[1])), 0, h))
        bx1 = int(np.clip(np.ceil(float(prompt_box[2])), bx0, w))
        by1 = int(np.clip(np.ceil(float(prompt_box[3])), by0, h))
        if bx1 > bx0 and by1 > by0:
            box_mask = np.zeros((h, w), dtype=bool)
            box_mask[by0:by1, bx0:bx1] = True

    comp_ids = list(range(1, n_labels))
    areas = {cid: int(stats[cid, cv2.CC_STAT_AREA]) for cid in comp_ids}
    valid_ids = [cid for cid in comp_ids if areas[cid] >= max(1, int(cfg.min_area_px))]
    if not valid_ids:
        # Khối u nhỏ hơn min_area_px: giữ thành phần lớn nhất để không mất hoàn toàn mask
        valid_ids = [max(comp_ids, key=lambda c: areas[c])]

    if box_mask is not None:
        overlaps = {cid: int(((labels == cid) & box_mask).sum()) for cid in valid_ids}
        overlapping = [cid for cid in valid_ids if overlaps[cid] > 0]
        if overlapping:
            valid_ids = overlapping

    largest_area = max(areas[cid] for cid in valid_ids)
    if cfg.keep_largest_only:
        best_cid = max(valid_ids, key=lambda c: areas[c])
        keep_ids = [best_cid]
    else:
        min_keep = max(int(cfg.min_area_px), int(round(float(cfg.min_component_ratio) * largest_area)))
        keep_ids = [cid for cid in valid_ids if areas[cid] >= min_keep]
        if not keep_ids:
            keep_ids = [max(valid_ids, key=lambda c: areas[c])]

    out = np.isin(labels, keep_ids)
    return out.astype(bool)


def map_mask_to_original(
    crop_mask: np.ndarray,
    crop_box: tuple[int, int, int, int],
    orig_shape: tuple[int, int],
) -> np.ndarray:
    """Ánh xạ ngược mặt nạ nhị phân từ vùng cắt sọ về kích thước ảnh MRI gốc `(H_orig, W_orig)`."""
    h_orig, w_orig = int(orig_shape[0]), int(orig_shape[1])
    x0, y0, x1, y1 = [int(v) for v in crop_box]
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    out = np.zeros((h_orig, w_orig), dtype=bool)
    src = (np.asarray(crop_mask) > 0).astype(np.uint8)
    if not src.any():
        return out
    resized = cv2.resize(src, (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
    out[y0:y1, x0:x1] = resized
    return out


def map_prob_to_original(
    crop_prob: np.ndarray,
    crop_box: tuple[int, int, int, int],
    orig_shape: tuple[int, int],
) -> np.ndarray:
    """Ánh xạ ngược bản đồ xác suất float32 từ vùng cắt sọ về kích thước ảnh MRI gốc `(H_orig, W_orig)`."""
    h_orig, w_orig = int(orig_shape[0]), int(orig_shape[1])
    x0, y0, x1, y1 = [int(v) for v in crop_box]
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    out = np.zeros((h_orig, w_orig), dtype=np.float32)
    src = np.asarray(crop_prob, dtype=np.float32)
    resized = cv2.resize(src, (cw, ch), interpolation=cv2.INTER_LINEAR)
    out[y0:y1, x0:x1] = np.clip(resized, 0.0, 1.0)
    return out


def map_box_to_original(
    box_1024: np.ndarray | list[float] | tuple[float, float, float, float],
    crop_box: tuple[int, int, int, int],
    src_size: tuple[int, int] = (1024, 1024),
) -> np.ndarray:
    """Quy đổi hộp `[x0, y0, x1, y1]` từ hệ tọa độ `src_size` (mặc định 1024x1024) về ảnh gốc."""
    x0_c, y0_c, x1_c, y1_c = [float(v) for v in crop_box]
    cw, ch = max(1.0, x1_c - x0_c), max(1.0, y1_c - y0_c)
    sh, sw = float(src_size[0]), float(src_size[1])
    b = np.asarray(box_1024, dtype=np.float32).reshape(4)
    return np.array(
        [
            x0_c + b[0] * (cw / sw),
            y0_c + b[1] * (ch / sh),
            x0_c + b[2] * (cw / sw),
            y0_c + b[3] * (ch / sh),
        ],
        dtype=np.float32,
    )


def map_points_to_original(
    points_1024: np.ndarray,
    crop_box: tuple[int, int, int, int],
    src_size: tuple[int, int] = (1024, 1024),
) -> np.ndarray:
    """Quy đổi tọa độ điểm `(K, 2)` từ hệ `src_size` (mặc định 1024x1024) về ảnh gốc."""
    x0_c, y0_c, x1_c, y1_c = [float(v) for v in crop_box]
    cw, ch = max(1.0, x1_c - x0_c), max(1.0, y1_c - y0_c)
    sh, sw = float(src_size[0]), float(src_size[1])
    pts = np.asarray(points_1024, dtype=np.float32).reshape(-1, 2).copy()
    pts[:, 0] = x0_c + pts[:, 0] * (cw / sw)
    pts[:, 1] = y0_c + pts[:, 1] * (ch / sh)
    return pts
