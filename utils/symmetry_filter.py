"""Prototype lọc đối xứng bán cầu não (Bilateral Symmetry Filtering) & đánh giá chất lượng ảnh MRI.

Mục tiêu hướng phát triển sau phân tích Failure Cases Tuần 6:
1. Ước lượng trục đường giữa não bộ `(midline_x, tilt_deg)` bằng tối ưu sai số đối xứng trên miền hộp sọ.
2. Tính bản đồ bất đối xứng hai bán cầu `A(x, y) = |I_aligned(x, y) - I_aligned(W - 1 - x, y)|` sau làm mịn
   Gaussian để triệt tiêu các điểm nóng đối xứng giả (não thất bên, đám rối màng mạch, khe Sylvius, thành sọ).
3. Tái trọng số bản đồ kích hoạt / saliency (`apply_bilateral_symmetry_filter`) kèm tùy chọn bảo vệ vùng
   yên bướm trung tâm (`enable_midline_guard`) cho các u đối xứng tự nhiên qua đường giữa (Pituitary).
4. Đo chỉ số chất lượng vật lý ảnh MRI (`compute_mri_quality_metrics`: Laplacian, Tenengrad, Motion Ghosting Ratio, CNR)
   để phát hiện ảnh nhiễu chuyển động / mờ ranh giới trên dữ liệu thật.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

__all__ = [
    "SymmetryFilterConfig",
    "SymmetryFilterDiagnostics",
    "MRIQualityMetrics",
    "estimate_brain_mask",
    "estimate_midline_axis",
    "compute_asymmetry_map",
    "apply_bilateral_symmetry_filter",
    "compute_mri_quality_metrics",
]


@dataclass
class SymmetryFilterConfig:
    """Cấu hình bộ lọc đối xứng bán cầu não (Bilateral Symmetry Filtering)."""

    max_shift_frac: float = 0.12
    max_angle_deg: float = 6.0
    smooth_sigma: float = 2.0
    asym_sigmoid_center: float = 0.22
    asym_sigmoid_slope: float = 12.0
    min_weight: float = 0.12
    symmetric_saliency_penalty: float = 0.55
    enable_midline_guard: bool = True
    midline_guard_frac: float = 0.045
    fp_suppression_thresh: float = 0.45
    fp_roi_asym_thresh: float = 0.18


@dataclass
class SymmetryFilterDiagnostics:
    """Thông số chẩn đoán của Bilateral Symmetry Filtering trên một lát cắt MRI."""

    midline_x: float
    tilt_deg: float
    global_symmetry_corr: float
    roi_mean_asymmetry: float
    peak_before: tuple[int, int]
    peak_after: tuple[int, int]
    peak_suppression_ratio: float
    saliency_energy_retained: float
    used_midline_guard: bool
    is_bilateral_fp_suspect: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "midline_x": round(float(self.midline_x), 2),
            "tilt_deg": round(float(self.tilt_deg), 2),
            "global_symmetry_corr": round(float(self.global_symmetry_corr), 4),
            "roi_mean_asymmetry": round(float(self.roi_mean_asymmetry), 4),
            "peak_before": list(self.peak_before),
            "peak_after": list(self.peak_after),
            "peak_suppression_ratio": round(float(self.peak_suppression_ratio), 4),
            "saliency_energy_retained": round(float(self.saliency_energy_retained), 4),
            "used_midline_guard": bool(self.used_midline_guard),
            "is_bilateral_fp_suspect": bool(self.is_bilateral_fp_suspect),
        }


@dataclass
class MRIQualityMetrics:
    """Chỉ số chất lượng ảnh MRI phục vụ nhận diện ca nhiễu chuyển động / mờ biên."""

    laplacian_var: float
    tenengrad: float
    ghosting_ratio: float
    edge_contrast_cnr: float
    snr_estimate: float
    blur_motion_score: float
    is_motion_or_blur_suspect: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "laplacian_var": round(float(self.laplacian_var), 6),
            "tenengrad": round(float(self.tenengrad), 6),
            "ghosting_ratio": round(float(self.ghosting_ratio), 6),
            "edge_contrast_cnr": round(float(self.edge_contrast_cnr), 4),
            "snr_estimate": round(float(self.snr_estimate), 4),
            "blur_motion_score": round(float(self.blur_motion_score), 4),
            "is_motion_or_blur_suspect": bool(self.is_motion_or_blur_suspect),
        }


def _to_gray_float(image: np.ndarray) -> np.ndarray:
    """Chuẩn hóa ảnh đầu vào (2D hoặc RGB/BGR) về mảng float32 hữu hạn trong đoạn `[0, 1]`."""
    arr = np.asarray(image)
    if arr.size == 0 or arr.ndim < 2:
        raise ValueError(f"Ảnh MRI đầu vào không hợp lệ: shape={arr.shape}")
    if arr.ndim == 3:
        if arr.shape[2] >= 3:
            arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        else:
            arr = arr[..., 0]
    arr = arr.astype(np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros(arr.shape, dtype=np.float32)
    if not finite.all():
        fill_val = float(np.median(arr[finite]))
        arr = np.where(finite, arr, fill_val)
    mn, mx = float(arr.min()), float(arr.max())
    if mx > 1.5:
        arr = arr / 255.0 if (mn >= 0.0 and mx <= 255.0) else (arr - mn) / max(mx - mn, 1e-6)
    elif mx > mn and (mn < 0.0 or mx > 1.0):
        arr = (arr - mn) / max(mx - mn, 1e-6)
    return np.clip(arr, 0.0, 1.0)


def estimate_brain_mask(gray: np.ndarray) -> np.ndarray:
    """Ước lượng vùng nhu mô não (foreground) tách khỏi nền đen bên ngoài hộp sọ."""
    g = _to_gray_float(gray)
    nz = g[g > 0.03]
    if nz.size < 16:
        return np.ones_like(g, dtype=bool)
    u8 = np.clip(g * 255.0, 0, 255).astype(np.uint8)
    otsu_val, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(0.05, 0.35 * (otsu_val / 255.0))
    mask = g > thresh
    mask = ndimage.binary_fill_holes(mask)
    labeled, n_comp = ndimage.label(mask)
    if n_comp > 1:
        sizes = np.bincount(labeled.ravel(), minlength=n_comp + 1)[1:]
        best_lbl = int(np.argmax(sizes)) + 1
        mask = labeled == best_lbl
    if mask.sum() < 0.04 * g.size:
        return g > 0.03
    return mask


def _warp_to_centered_axis(
    arr: np.ndarray,
    midline_x: float,
    cy: float,
    angle_deg: float,
    interp: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Xoay nhẹ quanh `(midline_x, cy)` và tịnh tiến để trục đối xứng nằm đúng giữa `W / 2`."""
    h, w = arr.shape[:2]
    target_cx = (w - 1) * 0.5
    m_rot = cv2.getRotationMatrix2D((float(midline_x), float(cy)), float(angle_deg), 1.0)
    m_rot[0, 2] += target_cx - float(midline_x)
    return cv2.warpAffine(arr.astype(np.float32), m_rot, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)


def _warp_from_centered_axis(
    arr: np.ndarray,
    midline_x: float,
    cy: float,
    angle_deg: float,
    interp: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Biến đổi ngược bản đồ từ hệ trục giữa `W / 2` về hệ tọa độ ảnh gốc."""
    h, w = arr.shape[:2]
    target_cx = (w - 1) * 0.5
    m_fwd = cv2.getRotationMatrix2D((float(midline_x), float(cy)), float(angle_deg), 1.0)
    m_fwd[0, 2] += target_cx - float(midline_x)
    m_inv = cv2.invertAffineTransform(m_fwd)
    return cv2.warpAffine(arr.astype(np.float32), m_inv, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)


def estimate_midline_axis(
    image: np.ndarray,
    brain_mask: np.ndarray | None = None,
    max_shift_frac: float = 0.12,
    max_angle_deg: float = 6.0,
) -> tuple[float, float, float]:
    """Ước lượng trục đối xứng dọc `(midline_x, cy, tilt_deg)` bằng tối ưu sai số đối xứng.

    Returns:
        `(midline_x, cy, best_angle_deg)` trong hệ tọa độ gốc `(W, H)`.
    """
    gray = _to_gray_float(image)
    h, w = gray.shape
    mask = estimate_brain_mask(gray) if brain_mask is None else np.asarray(brain_mask, dtype=bool)
    ys, xs = np.where(mask)
    if xs.size == 0:
        return (w - 1) * 0.5, (h - 1) * 0.5, 0.0

    cx0 = float(xs.mean())
    cy0 = float(ys.mean())

    # Downsample về cạnh tối đa 112px để tối ưu nhanh trong vài mili-giây
    scale = min(1.0, 112.0 / max(h, w))
    sw, sh = max(24, int(round(w * scale))), max(24, int(round(h * scale)))
    g_small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    g_small = ndimage.gaussian_filter(g_small, sigma=1.2)
    m_small = cv2.resize(mask.astype(np.float32), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0.5

    scx0 = cx0 * (sw / w)
    scy0 = cy0 * (sh / h)
    max_dx = max(2.0, max_shift_frac * sw)
    dx_cands = np.linspace(-max_dx, max_dx, 13)
    ang_cands = np.linspace(-max_angle_deg, max_angle_deg, 7) if max_angle_deg > 0 else np.array([0.0])

    best_loss = float("inf")
    best_dx = 0.0
    best_ang = 0.0

    for ang in ang_cands:
        for dx in dx_cands:
            mx = scx0 + float(dx)
            gw = _warp_to_centered_axis(g_small, mx, scy0, float(ang))
            mw = _warp_to_centered_axis(m_small.astype(np.float32), mx, scy0, float(ang), cv2.INTER_NEAREST) > 0.5
            inter = mw & mw[:, ::-1]
            if inter.sum() < 0.25 * m_small.sum():
                continue
            diff = np.abs(gw - gw[:, ::-1])[inter]
            # Phạt nhẹ độ lệch lớn để giữ ổn định khi khối u lớn làm lệch phân phối
            reg = 0.002 * abs(dx) / max(sw, 1) + 0.001 * abs(ang) / max(max_angle_deg, 1.0)
            loss = float(diff.mean()) + reg
            if loss < best_loss:
                best_loss = loss
                best_dx = float(dx)
                best_ang = float(ang)

    midline_x = float(np.clip(cx0 + best_dx * (w / sw), 0.1 * w, 0.9 * w))
    return midline_x, cy0, best_ang


def compute_asymmetry_map(
    image: np.ndarray,
    brain_mask: np.ndarray | None = None,
    midline_x: float | None = None,
    tilt_deg: float | None = None,
    smooth_sigma: float = 2.0,
    max_shift_frac: float = 0.12,
    max_angle_deg: float = 6.0,
) -> dict[str, Any]:
    """Tính bản đồ bất đối xứng hai bán cầu não trên lát cắt MRI."""
    gray = _to_gray_float(image)
    h, w = gray.shape
    mask = estimate_brain_mask(gray) if brain_mask is None else np.asarray(brain_mask, dtype=bool)
    ys, xs = np.where(mask)
    cy = float(ys.mean()) if ys.size else (h - 1) * 0.5

    if midline_x is None or tilt_deg is None:
        est_mx, cy, est_ang = estimate_midline_axis(
            gray, mask, max_shift_frac=max_shift_frac, max_angle_deg=max_angle_deg
        )
        midline_x = est_mx if midline_x is None else float(midline_x)
        tilt_deg = est_ang if tilt_deg is None else float(tilt_deg)

    g_smooth = ndimage.gaussian_filter(gray, sigma=max(0.0, float(smooth_sigma)))
    g_aligned = _warp_to_centered_axis(g_smooth, midline_x, cy, tilt_deg)
    m_aligned = _warp_to_centered_axis(mask.astype(np.float32), midline_x, cy, tilt_deg, cv2.INTER_NEAREST) > 0.5
    inter = m_aligned & m_aligned[:, ::-1]

    g_flip = g_aligned[:, ::-1]
    asym_aligned = np.abs(g_aligned - g_flip)
    signed_pos_aligned = np.maximum(0.0, g_aligned - g_flip)

    # Chuẩn hóa bất đối xứng theo độ phân tán nhu mô não lành để ổn định liên miền
    if inter.sum() >= 16:
        fg_vals = g_aligned[inter]
        scale_iqr = float(np.percentile(fg_vals, 95) - np.percentile(fg_vals, 5))
        scale_denom = max(scale_iqr, 0.15)
        v1 = g_aligned[inter] - g_aligned[inter].mean()
        v2 = g_flip[inter] - g_flip[inter].mean()
        denom = float(np.sqrt(np.sum(v1 * v1) * np.sum(v2 * v2)))
        sym_corr = float(np.sum(v1 * v2) / denom) if denom > 1e-8 else 1.0
    else:
        scale_denom = 1.0
        sym_corr = 0.0

    asym_norm_aligned = np.clip(asym_aligned / scale_denom, 0.0, 1.0)
    asym_map = _warp_from_centered_axis(asym_norm_aligned, midline_x, cy, tilt_deg)
    signed_pos_map = _warp_from_centered_axis(np.clip(signed_pos_aligned / scale_denom, 0.0, 1.0), midline_x, cy, tilt_deg)
    asym_map = np.clip(asym_map, 0.0, 1.0) * mask.astype(np.float32)

    return {
        "midline_x": float(midline_x),
        "cy": float(cy),
        "tilt_deg": float(tilt_deg),
        "brain_mask": mask,
        "global_symmetry_corr": float(np.clip(sym_corr, -1.0, 1.0)),
        "asymmetry_map": asym_map.astype(np.float32),
        "signed_pos_map": np.clip(signed_pos_map, 0.0, 1.0).astype(np.float32) * mask.astype(np.float32),
        "aligned_image": g_aligned.astype(np.float32),
        "aligned_asymmetry": asym_norm_aligned.astype(np.float32),
    }


def apply_bilateral_symmetry_filter(
    image: np.ndarray,
    saliency_map: np.ndarray,
    config: SymmetryFilterConfig | None = None,
    brain_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, SymmetryFilterDiagnostics]:
    """Lọc bản đồ saliency / chú ý bằng Bilateral Symmetry Filtering để triệt tiêu điểm nóng đối xứng giả.

    Cơ chế:
    - Những điểm nóng kích hoạt nằm trên cấu trúc đối xứng hai bên (não thất bên, đám rối màng mạch,
      khe Sylvius) có `asymmetry_map` thấp (và/hoặc `S_aligned` cao ở cả hai bán cầu) sẽ bị giảm trọng số.
    - Những vùng bất đối xứng một bán cầu (khối u thật cạnh não thất hoặc lệch bán cầu) được giữ nguyên năng lượng.
    - `enable_midline_guard=True`: bảo vệ các điểm nóng đơn khối nằm trực tiếp trên trục đường giữa
      `|x - midline_x| <= midline_guard_frac * W` (ví dụ u tuyến yên vùng yên bướm).
    """
    cfg = config or SymmetryFilterConfig()
    sal = np.nan_to_num(np.asarray(saliency_map, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    if sal.ndim != 2 or sal.size == 0:
        raise ValueError(f"saliency_map phải là mảng 2D khác rỗng, nhận được shape={sal.shape}")
    h, w = sal.shape[:2]
    s_max = float(sal.max()) if sal.size else 0.0
    if s_max <= 1e-8:
        asym_info = compute_asymmetry_map(image, brain_mask=brain_mask, smooth_sigma=cfg.smooth_sigma)
        asym_out = asym_info["asymmetry_map"]
        img_h, img_w = asym_out.shape[:2]
        mx_out = asym_info["midline_x"] * (w / max(img_w, 1))
        if asym_out.shape != (h, w):
            asym_out = cv2.resize(asym_out, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        diag = SymmetryFilterDiagnostics(
            midline_x=mx_out,
            tilt_deg=asym_info["tilt_deg"],
            global_symmetry_corr=asym_info["global_symmetry_corr"],
            roi_mean_asymmetry=0.0,
            peak_before=(h // 2, w // 2),
            peak_after=(h // 2, w // 2),
            peak_suppression_ratio=0.0,
            saliency_energy_retained=1.0,
            used_midline_guard=False,
            is_bilateral_fp_suspect=False,
        )
        return sal.copy(), asym_out, diag

    sal_norm = np.clip(sal / s_max, 0.0, 1.0)
    asym_info = compute_asymmetry_map(
        image,
        brain_mask=brain_mask,
        smooth_sigma=cfg.smooth_sigma,
        max_shift_frac=cfg.max_shift_frac,
        max_angle_deg=cfg.max_angle_deg,
    )
    asym_map = asym_info["asymmetry_map"]
    img_h, img_w = asym_map.shape[:2]
    mx = asym_info["midline_x"] * (w / max(img_w, 1))
    cy = asym_info["cy"] * (h / max(img_h, 1))
    if asym_map.shape != (h, w):
        asym_map = np.clip(cv2.resize(asym_map, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0).astype(np.float32)
    ang = asym_info["tilt_deg"]

    # Kiểm tra đối xứng ngay trên bản đồ saliency sau căn trục giữa
    sal_aligned = _warp_to_centered_axis(sal_norm, mx, cy, ang)
    sal_flip_aligned = sal_aligned[:, ::-1]
    bilateral_sal_overlap = np.minimum(sal_aligned, sal_flip_aligned)
    sal_overlap_map = np.clip(_warp_from_centered_axis(bilateral_sal_overlap, mx, cy, ang), 0.0, 1.0)

    # Trọng số mượt từ độ bất đối xứng ảnh (sigmoid) + phạt điểm nóng xuất hiện đối xứng ở cả 2 bên
    gate = 1.0 / (1.0 + np.exp(-cfg.asym_sigmoid_slope * (asym_map - cfg.asym_sigmoid_center)))
    asym_weight = cfg.min_weight + (1.0 - cfg.min_weight) * gate
    bilateral_penalty = 1.0 - cfg.symmetric_saliency_penalty * sal_overlap_map
    combined_weight = np.clip(asym_weight * bilateral_penalty, cfg.min_weight, 1.0)

    # Bảo vệ vùng yên bướm trực tâm (tránh xóa nhầm u tuyến yên nằm đúng trên đường giữa)
    peak_y, peak_x = np.unravel_index(int(np.argmax(sal_norm)), sal_norm.shape)
    used_guard = False
    if cfg.enable_midline_guard:
        # Chỉ kích hoạt guard nếu đỉnh saliency chính nằm ngay trên trục đường giữa (u tuyến yên/sellar)
        if abs(peak_x - mx) <= cfg.midline_guard_frac * w and (0.28 * h <= peak_y <= 0.78 * h):
            band_half = max(3, int(round(cfg.midline_guard_frac * w)))
            y0, y1 = max(0, int(peak_y - band_half)), min(h, int(peak_y + band_half + 1))
            x_l = max(0, int(round(mx - band_half)))
            x_r = min(w, int(round(mx + band_half + 1)))
            center_roi = sal_norm[y0:y1, x_l:x_r]
            center_patch = float(center_roi.mean()) if center_roi.size else 0.0
            flank_l_roi = sal_norm[y0:y1, max(0, x_l - 2 * band_half):x_l]
            flank_r_roi = sal_norm[y0:y1, x_r:min(w, x_r + 2 * band_half)]
            flank_l = float(flank_l_roi.mean()) if flank_l_roi.size else 0.0
            flank_r = float(flank_r_roi.mean()) if flank_r_roi.size else 0.0
            if center_patch >= max(flank_l, flank_r):
                xx = np.arange(w, dtype=np.float32)[None, :]
                yy = np.arange(h, dtype=np.float32)[:, None]
                sigma_x = max(2.0, cfg.midline_guard_frac * w)
                sigma_y = max(4.0, 0.14 * h)
                guard_bell = 0.85 * np.exp(-0.5 * (((xx - mx) / sigma_x) ** 2 + ((yy - peak_y) / sigma_y) ** 2))
                combined_weight = np.maximum(combined_weight, guard_bell)
                used_guard = True

    filtered_norm = np.clip(sal_norm * combined_weight, 0.0, 1.0)
    filtered_raw = filtered_norm * s_max

    roi_mask = sal_norm >= 0.5
    roi_asym = float(asym_map[roi_mask].mean()) if roi_mask.any() else float(asym_map[peak_y, peak_x])

    # Đo tỷ lệ suy giảm tại đỉnh kích hoạt ban đầu & tỷ lệ năng lượng giữ lại
    val_before = float(sal_norm[peak_y, peak_x])
    val_after_at_peak = float(filtered_norm[peak_y, peak_x])
    peak_suppression = 1.0 - (val_after_at_peak / max(val_before, 1e-8))
    energy_retained = float(filtered_norm.sum() / max(float(sal_norm.sum()), 1e-8))

    after_y, after_x = np.unravel_index(int(np.argmax(filtered_norm)), filtered_norm.shape)
    is_fp_suspect = (
        not used_guard
        and peak_suppression >= cfg.fp_suppression_thresh
        and roi_asym <= cfg.fp_roi_asym_thresh
    )

    diag = SymmetryFilterDiagnostics(
        midline_x=mx,
        tilt_deg=ang,
        global_symmetry_corr=asym_info["global_symmetry_corr"],
        roi_mean_asymmetry=roi_asym,
        peak_before=(int(peak_y), int(peak_x)),
        peak_after=(int(after_y), int(after_x)),
        peak_suppression_ratio=float(np.clip(peak_suppression, 0.0, 1.0)),
        saliency_energy_retained=float(np.clip(energy_retained, 0.0, 1.0)),
        used_midline_guard=used_guard,
        is_bilateral_fp_suspect=bool(is_fp_suspect),
    )
    return filtered_raw.astype(np.float32), asym_map, diag


def compute_mri_quality_metrics(
    image: np.ndarray,
    brain_mask: np.ndarray | None = None,
) -> MRIQualityMetrics:
    """Đánh giá độ sắc nét biên và mức độ nghi ngờ nhiễu chuyển động (Motion Artifact / Blur) trên MRI."""
    gray = _to_gray_float(image)
    mask = estimate_brain_mask(gray) if brain_mask is None else np.asarray(brain_mask, dtype=bool)
    fg = mask if mask.sum() >= 16 else np.ones_like(gray, dtype=bool)

    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    lap_var = float(np.var(lap[fg]))

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_sq = gx * gx + gy * gy
    tenengrad = float(np.mean(grad_sq[fg]))

    # Năng lượng bóng ma (ghosting) ở vùng không khí bên ngoài hộp sọ
    # Dùng ngưỡng chặt hơn (0.70 * Otsu) cho vùng lõi sọ để bóng ma cường độ trung bình không bị gộp vào foreground
    u8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    otsu_norm = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0] / 255.0
    fg_core = ndimage.binary_fill_holes(gray > max(0.12, 0.70 * otsu_norm))
    bg = ~ndimage.binary_dilation(fg_core if fg_core.sum() >= 16 else fg, iterations=4)
    fg_mean = float(np.mean(gray[fg]))
    if bg.sum() >= 32:
        bg_vals = gray[bg]
        bg_std = max(float(np.std(bg_vals)), 1e-4)
        ghosting_ratio = float(np.mean(bg_vals) / max(fg_mean, 1e-4))
        snr_est = float(fg_mean / bg_std)
    else:
        ghosting_ratio = 0.0
        snr_est = float(fg_mean / max(float(np.std(gray[fg])), 1e-4))

    # CNR cục bộ dựa trên chênh lệch gradient biên nhu mô
    grad_mag = np.sqrt(grad_sq)
    p90_grad = float(np.percentile(grad_mag[fg], 90))
    fg_iqr = max(float(np.percentile(gray[fg], 75) - np.percentile(gray[fg], 25)), 1e-4)
    edge_cnr = float(p90_grad / fg_iqr)

    # Điểm chất lượng tổng hợp trong [0, 1]: cao = sắc nét, thấp = mờ / nhiễu chuyển động
    sharp_norm = min(1.0, lap_var / 0.012)
    ten_norm = min(1.0, tenengrad / 0.08)
    ghost_pen = min(1.0, ghosting_ratio / 0.15)
    quality_score = float(np.clip(0.45 * sharp_norm + 0.40 * ten_norm + 0.15 * (1.0 - ghost_pen), 0.0, 1.0))

    is_suspect = (lap_var < 0.0025 and tenengrad < 0.025) or (ghosting_ratio > 0.10 and lap_var < 0.005)
    return MRIQualityMetrics(
        laplacian_var=lap_var,
        tenengrad=tenengrad,
        ghosting_ratio=ghosting_ratio,
        edge_contrast_cnr=edge_cnr,
        snr_estimate=snr_est,
        blur_motion_score=quality_score,
        is_motion_or_blur_suspect=bool(is_suspect),
    )
