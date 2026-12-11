"""Phân tích Không giám sát (PCA, t-SNE, K-Means) & Đối sánh Học máy Cổ điển (PCA + SVM / Random Forest) với ViT / ViT-LoRA.

Kịch bản thực hiện tự động hai nhóm thực nghiệm trên dữ liệu MRI đã tiền xử lý:
1. Học không giám sát (Unsupervised Learning):
   - Trích xuất đặc trưng hình thái - bức xạ MRI 682 chiều (lưới cường độ không gian, thống kê phân vị,
     bất đối xứng hai bán cầu não trái-phải, histogram hướng gradient Sobel và độ sắc nét Laplacian)
     hoặc embedding [CLS] của ViT đóng băng (tùy chọn `--feature-mode vit_cls`).
   - Giảm chiều tuyến tính bằng PCA (phổ phương sai tích lũy 80%/90%/95% & chiếu 2D).
   - Giảm chiều phi tuyến bằng t-SNE (trực quan hóa cấu trúc đa tạp 4 lớp u trên BRISC 2025 và độ lệch miền DS1-DS4).
   - Phân cụm K-Means (khảo sát k in {2..8} theo Silhouette Score, Inertia, ARI, NMI, Purity).
2. Học máy cổ điển đối sánh với Deep Learning / PEFT:
   - Huấn luyện và tinh chỉnh siêu tham số `PCA + Random Forest` và `PCA + SVM (RBF)` không rò rỉ dữ liệu:
     + Đánh giá trên tập Test chuẩn của Dataset 3 (`BRISC 2025`, 4 lớp, `n = 900`).
     + Đánh giá 5-Fold Stratified Cross-Validation trên Dataset 1 (`Navoneel`, nhị phân, `n = 253`).
   - Tổng hợp bảng đối sánh định lượng trực tiếp với `ViT Linear Probing` (Tuần 2),
     `ViT Full Fine-tuning` (Tuần 2) và `ViT-LoRA (r = 8)` (Tuần 3).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


CLASS_NAMES_4 = ["no_tumor", "glioma", "meningioma", "pituitary"]
CLASS_DISPLAY_4 = ["No Tumor", "Glioma", "Meningioma", "Pituitary"]
DATASET_DISPLAY = {
    "navoneel": "DS1: Navoneel (2D Binary)",
    "indk214": "DS2: indk214 (2D 4-Class)",
    "brisc2025": "DS3: BRISC 2025 (Multi-plane)",
    "brats2020": "DS4: BraTS2020 (3-Ch NIfTI)",
}


def _read_bgr_unicode(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def extract_mri_radiomic_features(
    img_bgr_or_rgb: np.ndarray,
    input_color: str = "bgr",
) -> np.ndarray:
    """Trích xuất vector đặc trưng 682 chiều cho một lát cắt MRI đã cắt hộp sọ.

    Thành phần đặc trưng (tổng 682 chiều):
      - Lưới cường độ không gian 24x24 chuẩn hóa [0, 1] (576 chiều).
      - Thống kê toàn cục & phân vị vùng nhu mô não + 4 góc phần tư + tâm/ngoại vi (32 chiều).
      - Độ bất đối xứng hai bán cầu trái - phải theo dải dọc & tương quan đối xứng (16 chiều).
      - Gradient Sobel (thống kê biên + histogram hướng 2x2x8 ô) & độ sắc nét Laplacian + tương phản cục bộ (52 chiều).
      - Chênh lệch liên kênh cho ảnh đa xung [FLAIR, T1ce, T2] (6 chiều).
    """
    if img_bgr_or_rgb.ndim == 2:
        gray = img_bgr_or_rgb.astype(np.float32)
        ch_diff_feats = np.zeros(6, dtype=np.float32)
    else:
        img_f = img_bgr_or_rgb.astype(np.float32) / 255.0
        cvt_code = cv2.COLOR_RGB2GRAY if input_color.lower() == "rgb" else cv2.COLOR_BGR2GRAY
        gray = cv2.cvtColor(img_bgr_or_rgb, cvt_code).astype(np.float32)
        d01 = img_f[:, :, 0] - img_f[:, :, 1]
        d12 = img_f[:, :, 1] - img_f[:, :, 2]
        d02 = img_f[:, :, 0] - img_f[:, :, 2]
        ch_diff_feats = np.array(
            [
                float(np.mean(d01)), float(np.std(d01)),
                float(np.mean(d12)), float(np.std(d12)),
                float(np.mean(d02)), float(np.std(d02)),
            ],
            dtype=np.float32,
        )

    img64 = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA) / 255.0
    img24 = cv2.resize(gray, (24, 24), interpolation=cv2.INTER_AREA) / 255.0
    spatial_grid = img24.reshape(-1).astype(np.float32)  # 576 chiều

    # 1. Thống kê cường độ vùng não & phân vùng giải phẫu (32 chiều)
    brain_vals = img64[img64 > 0.04]
    if brain_vals.size < 16:
        brain_vals = img64.reshape(-1)

    mean_v = float(np.mean(brain_vals))
    std_v = float(np.std(brain_vals)) + 1e-6
    centered = (brain_vals - mean_v) / std_v
    skew_v = float(np.mean(centered ** 3))
    kurt_v = float(np.mean(centered ** 4) - 3.0)

    hist16, _ = np.histogram(brain_vals, bins=16, range=(0.0, 1.0), density=False)
    prob16 = hist16.astype(np.float64) / max(float(np.sum(hist16)), 1.0)
    entropy_v = float(-np.sum(prob16 * np.log2(np.clip(prob16, 1e-12, 1.0))))
    brain_area_ratio = float(np.mean(img64 > 0.04))

    pcts = np.percentile(brain_vals, [5, 10, 25, 50, 75, 90, 95, 99]).astype(np.float32)
    iqr_v = float(pcts[4] - pcts[2])
    hi_intensity_ratio = float(np.mean(brain_vals > (mean_v + 1.25 * std_v)))

    # 4 góc phần tư + vùng lõi trung tâm vs vành ngoại vi (dural/cortical)
    q_tl = img64[:32, :32]
    q_tr = img64[:32, 32:]
    q_bl = img64[32:, :32]
    q_br = img64[32:, 32:]
    core = img64[16:48, 16:48]
    ring_mask = np.ones((64, 64), dtype=bool)
    ring_mask[16:48, 16:48] = False
    ring = img64[ring_mask]
    inf_sellar = img64[36:58, 20:44]  # Vùng tuyến yên / nền sọ dưới

    zone_stats = np.array(
        [
            mean_v, std_v, skew_v, kurt_v, entropy_v, brain_area_ratio, iqr_v, hi_intensity_ratio,
            *pcts.tolist(),
            float(np.mean(q_tl)), float(np.std(q_tl)),
            float(np.mean(q_tr)), float(np.std(q_tr)),
            float(np.mean(q_bl)), float(np.std(q_bl)),
            float(np.mean(q_br)), float(np.std(q_br)),
            float(np.mean(core)), float(np.std(core)),
            float(np.mean(ring)), float(np.std(ring)),
            float(np.mean(inf_sellar)), float(np.std(inf_sellar)),
            float(np.max(img64)), float(np.mean(img64 > 0.75)),
        ],
        dtype=np.float32,
    )  # 8 + 8 + 16 = 32 chiều

    # 2. Bất đối xứng hai bán cầu não trái - phải (16 chiều)
    left_hemi = img64[:, :32]
    right_hemi_flipped = img64[:, 32:][:, ::-1]
    asym_map = np.abs(left_hemi - right_hemi_flipped)
    signed_asym = left_hemi - right_hemi_flipped

    l_flat = left_hemi.reshape(-1)
    r_flat = right_hemi_flipped.reshape(-1)
    denom_lr = float(np.std(l_flat) * np.std(r_flat))
    lr_corr = float(np.mean((l_flat - np.mean(l_flat)) * (r_flat - np.mean(r_flat))) / (denom_lr + 1e-6))

    strip_asym = np.array(
        [float(np.mean(asym_map[r * 8:(r + 1) * 8, :])) for r in range(8)],
        dtype=np.float32,
    )
    asym_feats = np.array(
        [
            float(np.mean(asym_map)),
            float(np.std(asym_map)),
            float(np.max(asym_map)),
            float(np.percentile(asym_map, 90)),
            float(np.percentile(asym_map, 95)),
            float(np.mean(np.abs(signed_asym) > 0.20)),
            float(np.abs(np.mean(signed_asym))),
            lr_corr,
            *strip_asym.tolist(),
        ],
        dtype=np.float32,
    )  # 16 chiều

    # 3. Đặc trưng Gradient Sobel, HOG 2x2x8 & kết cấu Laplacian (52 chiều)
    gx = cv2.Sobel(img64, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img64, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy + 1e-12)
    ang = (np.arctan2(gy, gx) + np.pi) % np.pi  # [0, pi) không dấu chia 8 bin

    hog_bins: List[float] = []
    bin_edges = np.linspace(0.0, np.pi, 9)
    for r in range(2):
        for c in range(2):
            sub_m = mag[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32]
            sub_a = ang[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32]
            h_cell, _ = np.histogram(sub_a, bins=bin_edges, weights=sub_m)
            h_norm = h_cell / (np.linalg.norm(h_cell) + 1e-6)
            hog_bins.extend(h_norm.astype(np.float32).tolist())  # 4 * 8 = 32 chiều

    lap = np.abs(cv2.Laplacian(img64, cv2.CV_32F, ksize=3))
    patch_stds = img64.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64).std(axis=1)
    patch_means = img64.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64).mean(axis=1)

    grad_tex_feats = np.array(
        [
            float(np.mean(mag)),
            float(np.std(mag)),
            float(np.percentile(mag, 90)),
            float(np.percentile(mag, 95)),
            float(np.mean(mag * mag)),
            float(np.mean(lap)),
            float(np.std(lap)),
            float(np.percentile(lap, 90)),
            float(np.percentile(lap, 95)),
            float(np.max(lap)),
            float(np.mean(patch_stds)),
            float(np.std(patch_stds)),
            float(np.max(patch_stds)),
            float(np.percentile(patch_stds, 90)),
            float(np.std(patch_means)),
            float(np.max(patch_means) - np.min(patch_means)),
            float(np.percentile(patch_means, 90) - np.percentile(patch_means, 10)),
            float(np.mean(mag[:32, :]) - np.mean(mag[32:, :])),
            float(np.mean( np.abs(mag[:, :32] - mag[:, 32:][:, ::-1]) )),
            float(np.mean(lap[16:48, 16:48]) / (np.mean(lap) + 1e-6)),
            *hog_bins,
        ],
        dtype=np.float32,
    )  # 20 + 32 = 52 chiều

    feat = np.concatenate([spatial_grid, zone_stats, asym_feats, grad_tex_feats, ch_diff_feats], axis=0)
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_features_from_records(
    records: Sequence[Dict[str, Any]],
    repo_root: Path,
    feature_mode: str = "radiomic",
    vit_model_name: str = "google/vit-base-patch16-224-in21k",
    batch_size: int = 32,
) -> np.ndarray:
    """Trích xuất ma trận đặc trưng [N, D] từ danh sách bản ghi annotation."""
    if len(records) == 0:
        raise ValueError("Danh sách bản ghi rỗng, không thể trích xuất đặc trưng.")

    if feature_mode == "radiomic":
        feats: List[np.ndarray] = []
        for rec in records:
            img_path = repo_root / rec["img_path"]
            img = _read_bgr_unicode(img_path)
            if img is None:
                raise FileNotFoundError(f"Không đọc được ảnh MRI: {rec['img_path']}")
            feats.append(extract_mri_radiomic_features(img, input_color="bgr"))
        return np.stack(feats, axis=0)

    if feature_mode == "vit_cls":
        import torch
        from transformers import ViTModel

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone = ViTModel.from_pretrained(vit_model_name).to(device)
        backbone.eval()
        all_cls: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(records), batch_size):
                batch_recs = records[start:start + batch_size]
                imgs_t = []
                for rec in batch_recs:
                    img = _read_bgr_unicode(repo_root / rec["img_path"])
                    if img is None:
                        raise FileNotFoundError(f"Không đọc được ảnh MRI: {rec['img_path']}")
                    rgb = cv2.cvtColor(cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                    tensor = (rgb.astype(np.float32) / 255.0 - 0.5) / 0.5
                    imgs_t.append(np.transpose(tensor, (2, 0, 1)))
                x = torch.from_numpy(np.stack(imgs_t, axis=0)).to(device)
                cls_emb = backbone(pixel_values=x).last_hidden_state[:, 0, :].cpu().numpy()
                all_cls.append(cls_emb.astype(np.float32))
        return np.concatenate(all_cls, axis=0)

    raise ValueError(f"Chế độ đặc trưng không hợp lệ: {feature_mode}")


def compute_cluster_purity(y_true: np.ndarray, y_cluster: np.ndarray) -> float:
    """Tính độ tinh khiết phân cụm (Cluster Purity) so với nhãn thực."""
    cm = confusion_matrix(y_true, y_cluster)
    return float(np.sum(np.max(cm, axis=0)) / max(len(y_true), 1))


def run_unsupervised_core(
    X: np.ndarray,
    y_true: np.ndarray,
    k_values: Sequence[int] = (2, 3, 4, 5, 6, 7, 8),
    primary_k: int = 4,
    tsne_perplexity: float = 30.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Thực thi trọn bộ PCA + t-SNE + K-Means trên ma trận đặc trưng [N, D]."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    max_comp = min(256, X_scaled.shape[0] - 1, X_scaled.shape[1])
    pca_full = PCA(n_components=max_comp, random_state=seed)
    X_pca_full = pca_full.fit_transform(X_scaled)
    evr = pca_full.explained_variance_ratio_
    cum_evr = np.cumsum(evr)

    def _n_for_threshold(thresh: float) -> Tuple[int, bool]:
        reached = bool(cum_evr.size > 0 and cum_evr[-1] >= thresh)
        idx = int(np.searchsorted(cum_evr, thresh))
        return int(min(idx + 1, max_comp)), reached

    pca_dim_cluster = min(64, max_comp)
    X_cluster = X_pca_full[:, :pca_dim_cluster]

    kmeans_rows: List[Dict[str, Any]] = []
    primary_clusters: Optional[np.ndarray] = None
    for k in k_values:
        if k >= X_cluster.shape[0]:
            continue
        km = KMeans(n_clusters=k, n_init=15, random_state=seed)
        labels_k = km.fit_predict(X_cluster)
        sil = float(silhouette_score(X_cluster, labels_k))
        dbi = float(davies_bouldin_score(X_cluster, labels_k))
        ari = float(adjusted_rand_score(y_true, labels_k))
        nmi = float(normalized_mutual_info_score(y_true, labels_k))
        purity = compute_cluster_purity(y_true, labels_k)
        kmeans_rows.append(
            {
                "k": int(k),
                "inertia": float(km.inertia_),
                "silhouette": sil,
                "davies_bouldin": dbi,
                "ari": ari,
                "nmi": nmi,
                "purity": purity,
            }
        )
        if k == primary_k:
            primary_clusters = labels_k

    if primary_clusters is None:
        km_prim = KMeans(n_clusters=min(primary_k, X_cluster.shape[0] - 1), n_init=15, random_state=seed)
        primary_clusters = km_prim.fit_predict(X_cluster)

    tsne_dim_in = min(50, max_comp)
    max_valid_perp = max(1.0, float(X_scaled.shape[0] - 1) - 1e-3)
    eff_perplexity = float(min(tsne_perplexity, max_valid_perp, max(1.0, (X_scaled.shape[0] - 1) / 3.5)))
    tsne = TSNE(
        n_components=2,
        perplexity=eff_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    )
    X_tsne_2d = tsne.fit_transform(X_pca_full[:, :tsne_dim_in])

    n80, reached80 = _n_for_threshold(0.80)
    n90, reached90 = _n_for_threshold(0.90)
    n95, reached95 = _n_for_threshold(0.95)
    return {
        "n_samples": int(X.shape[0]),
        "n_raw_features": int(X.shape[1]),
        "max_pca_components": int(max_comp),
        "pc1_var": float(evr[0]),
        "pc2_var": float(evr[1]) if max_comp > 1 else 0.0,
        "top10_cum_var": float(cum_evr[min(9, max_comp - 1)]),
        "top32_cum_var": float(cum_evr[min(31, max_comp - 1)]),
        "top64_cum_var": float(cum_evr[min(63, max_comp - 1)]),
        "top128_cum_var": float(cum_evr[min(127, max_comp - 1)]),
        "n_comp_80pct": n80,
        "n_comp_80pct_reached": reached80,
        "n_comp_90pct": n90,
        "n_comp_90pct_reached": reached90,
        "n_comp_95pct": n95,
        "n_comp_95pct_reached": reached95,
        "explained_variance_ratio": evr.tolist(),
        "cumulative_variance_ratio": cum_evr.tolist(),
        "kmeans_sweep": kmeans_rows,
        "pca_2d": X_pca_full[:, :2],
        "tsne_2d": X_tsne_2d,
        "primary_clusters": primary_clusters,
    }


def evaluate_multiclass_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    no_tumor_idx: int = 0,
) -> Dict[str, Any]:
    """Tính đầy đủ các thước đo phân loại đa lớp và độ nhạy phát hiện khối u (Tumor Recall)."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    try:
        auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")

    y_bin_true = (y_true != no_tumor_idx).astype(int)
    y_bin_pred = (y_pred != no_tumor_idx).astype(int)
    tumor_prob = 1.0 - y_prob[:, no_tumor_idx]
    tumor_precision = float(precision_score(y_bin_true, y_bin_pred, zero_division=0))
    tumor_recall = float(recall_score(y_bin_true, y_bin_pred, zero_division=0))
    tumor_f1 = float(f1_score(y_bin_true, y_bin_pred, zero_division=0))
    try:
        tumor_auc = float(roc_auc_score(y_bin_true, tumor_prob))
    except ValueError:
        tumor_auc = float("nan")

    per_class: Dict[str, Dict[str, float]] = {}
    for idx, cname in enumerate(CLASS_NAMES_4):
        mask_c = y_true == idx
        pred_c = y_pred == idx
        tp = int(np.sum(mask_c & pred_c))
        fp = int(np.sum((~mask_c) & pred_c))
        fn = int(np.sum(mask_c & (~pred_c)))
        p_c = tp / max(tp + fp, 1)
        r_c = tp / max(tp + fn, 1)
        f1_c = 2 * p_c * r_c / max(p_c + r_c, 1e-12)
        per_class[cname] = {
            "precision": float(p_c),
            "recall": float(r_c),
            "f1": float(f1_c),
            "support": int(np.sum(mask_c)),
        }

    return {
        "n": int(len(y_true)),
        "accuracy": acc,
        "macro_precision": prec,
        "macro_recall": rec,
        "macro_f1": f1,
        "macro_auc": auc,
        "tumor_precision": tumor_precision,
        "tumor_recall": tumor_recall,
        "tumor_f1": tumor_f1,
        "tumor_auc": tumor_auc,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def train_and_eval_pca_ml_multiclass(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    pca_dims: Sequence[int] = (64, 128),
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Huấn luyện, chọn siêu tham số trên Val và đánh giá trên Test cho `PCA + RF` và `PCA + SVM (RBF)`."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_va_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_test)

    max_valid_dim = min(X_tr_s.shape[0] - 1, X_tr_s.shape[1])
    valid_dims = sorted({min(d, max_valid_dim) for d in pca_dims if min(d, max_valid_dim) >= 2})

    pca_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    for d in valid_dims:
        pca = PCA(n_components=d, random_state=seed)
        tr_p = pca.fit_transform(X_tr_s)
        va_p = pca.transform(X_va_s)
        te_p = pca.transform(X_te_s)
        pca_cache[d] = (tr_p, va_p, te_p, float(np.sum(pca.explained_variance_ratio_)))

    # 1. PCA + Random Forest
    best_rf_cfg: Optional[Tuple[int, int, Optional[int]]] = None
    best_rf_val_f1 = -1.0
    for d in valid_dims:
        tr_p, va_p, _, _ = pca_cache[d]
        for n_est, max_depth in [(300, 20), (500, None)]:
            clf = RandomForestClassifier(
                n_estimators=n_est,
                max_depth=max_depth,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed,
            )
            clf.fit(tr_p, y_train)
            va_pred = clf.predict(va_p)
            va_f1 = float(f1_score(y_val, va_pred, average="macro", zero_division=0))
            if va_f1 > best_rf_val_f1:
                best_rf_val_f1 = va_f1
                best_rf_cfg = (d, n_est, max_depth)

    assert best_rf_cfg is not None
    d_rf, n_est_rf, md_rf = best_rf_cfg
    tr_p, _, te_p, var_rf = pca_cache[d_rf]
    t0 = time.perf_counter()
    rf_final = RandomForestClassifier(
        n_estimators=n_est_rf,
        max_depth=md_rf,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    rf_final.fit(tr_p, y_train)
    rf_train_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    rf_pred = rf_final.predict(te_p)
    rf_prob = rf_final.predict_proba(te_p)
    rf_infer_sec = time.perf_counter() - t0
    rf_metrics = evaluate_multiclass_predictions(y_test, rf_pred, rf_prob)
    rf_metrics.update(
        {
            "best_pca_components": int(d_rf),
            "pca_variance_retained": var_rf,
            "best_params": {"n_estimators": n_est_rf, "max_depth": md_rf},
            "val_macro_f1": best_rf_val_f1,
            "train_sec": float(rf_train_sec),
            "test_infer_sec": float(rf_infer_sec),
        }
    )

    # 2. PCA + SVM (RBF)
    best_svm_cfg: Optional[Tuple[int, float]] = None
    best_svm_val_f1 = -1.0
    for d in valid_dims:
        tr_p, va_p, _, _ = pca_cache[d]
        for c_val in (2.0, 5.0, 10.0):
            svm = SVC(
                C=c_val,
                kernel="rbf",
                gamma="scale",
                class_weight="balanced",
                probability=False,
                random_state=seed,
            )
            svm.fit(tr_p, y_train)
            va_pred = svm.predict(va_p)
            va_f1 = float(f1_score(y_val, va_pred, average="macro", zero_division=0))
            if va_f1 > best_svm_val_f1:
                best_svm_val_f1 = va_f1
                best_svm_cfg = (d, c_val)

    assert best_svm_cfg is not None
    d_svm, c_svm = best_svm_cfg
    tr_p, _, te_p, var_svm = pca_cache[d_svm]
    t0 = time.perf_counter()
    svm_final = SVC(
        C=c_svm,
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=seed,
    )
    svm_final.fit(tr_p, y_train)
    svm_train_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    svm_pred = svm_final.predict(te_p)
    svm_prob = svm_final.predict_proba(te_p)
    svm_infer_sec = time.perf_counter() - t0
    svm_metrics = evaluate_multiclass_predictions(y_test, svm_pred, svm_prob)
    svm_metrics.update(
        {
            "best_pca_components": int(d_svm),
            "pca_variance_retained": var_svm,
            "best_params": {"C": c_svm, "kernel": "rbf", "gamma": "scale"},
            "val_macro_f1": best_svm_val_f1,
            "train_sec": float(svm_train_sec),
            "test_infer_sec": float(svm_infer_sec),
        }
    )

    return {"pca_rf": rf_metrics, "pca_svm": svm_metrics}


def run_ds1_5fold_cv_pca_ml(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    pca_dims: Sequence[int] = (32, 64),
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Đánh giá 5-Fold Stratified Cross-Validation không rò rỉ trên DS1 (Navoneel, nhị phân)."""
    unique_folds = sorted(int(f) for f in np.unique(folds))
    results: Dict[str, Dict[str, Any]] = {}

    for model_key in ("pca_rf", "pca_svm"):
        oof_pred = np.zeros_like(y)
        oof_prob = np.zeros(len(y), dtype=np.float64)
        fold_accs, fold_precs, fold_recs, fold_f1s, fold_aucs = [], [], [], [], []
        chosen_configs: List[Dict[str, Any]] = []

        for f_id in unique_folds:
            te_mask = folds == f_id
            tr_full_idx = np.where(~te_mask)[0]
            te_idx = np.where(te_mask)[0]

            X_tr_full, y_tr_full = X[tr_full_idx], y[tr_full_idx]
            X_te, y_te = X[te_idx], y[te_idx]

            # Tách inner-validation 20% từ 4 fold huấn luyện để chọn siêu tham số không rò rỉ
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed + f_id)
            in_tr, in_va = next(sss.split(X_tr_full, y_tr_full))

            sc_in = StandardScaler()
            X_in_tr = sc_in.fit_transform(X_tr_full[in_tr])
            X_in_va = sc_in.transform(X_tr_full[in_va])
            y_in_tr, y_in_va = y_tr_full[in_tr], y_tr_full[in_va]

            max_in_d = min(X_in_tr.shape[0] - 1, X_in_tr.shape[1])
            cand_dims = sorted({min(d, max_in_d) for d in pca_dims if min(d, max_in_d) >= 2})

            best_score = -1.0
            best_cfg: Dict[str, Any] = {}
            for d in cand_dims:
                pca_in = PCA(n_components=d, random_state=seed)
                tr_p = pca_in.fit_transform(X_in_tr)
                va_p = pca_in.transform(X_in_va)

                if model_key == "pca_rf":
                    for n_est, m_depth in [(200, 10), (300, None)]:
                        clf = RandomForestClassifier(
                            n_estimators=n_est,
                            max_depth=m_depth,
                            class_weight="balanced_subsample",
                            n_jobs=-1,
                            random_state=seed,
                        )
                        clf.fit(tr_p, y_in_tr)
                        sc = float(f1_score(y_in_va, clf.predict(va_p), zero_division=0))
                        if sc > best_score:
                            best_score = sc
                            best_cfg = {"pca_components": d, "n_estimators": n_est, "max_depth": m_depth}
                else:
                    for c_val in (1.0, 5.0, 10.0):
                        clf = SVC(C=c_val, kernel="rbf", gamma="scale", class_weight="balanced", random_state=seed)
                        clf.fit(tr_p, y_in_tr)
                        sc = float(f1_score(y_in_va, clf.predict(va_p), zero_division=0))
                        if sc > best_score:
                            best_score = sc
                            best_cfg = {"pca_components": d, "C": c_val}

            # Huấn luyện lại trên toàn bộ 4 fold train với cấu hình tốt nhất
            sc_outer = StandardScaler()
            X_tr_s = sc_outer.fit_transform(X_tr_full)
            X_te_s = sc_outer.transform(X_te)
            d_final = min(best_cfg["pca_components"], X_tr_s.shape[0] - 1, X_tr_s.shape[1])
            pca_outer = PCA(n_components=d_final, random_state=seed)
            tr_p_out = pca_outer.fit_transform(X_tr_s)
            te_p_out = pca_outer.transform(X_te_s)

            if model_key == "pca_rf":
                model = RandomForestClassifier(
                    n_estimators=best_cfg["n_estimators"],
                    max_depth=best_cfg["max_depth"],
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=seed,
                )
            else:
                model = SVC(
                    C=best_cfg["C"],
                    kernel="rbf",
                    gamma="scale",
                    class_weight="balanced",
                    probability=True,
                    random_state=seed,
                )

            model.fit(tr_p_out, y_tr_full)
            pred_f = model.predict(te_p_out)
            prob_f = model.predict_proba(te_p_out)[:, 1]

            oof_pred[te_idx] = pred_f
            oof_prob[te_idx] = prob_f
            chosen_configs.append({"fold": f_id, **best_cfg})

            fold_accs.append(float(accuracy_score(y_te, pred_f)))
            fold_precs.append(float(precision_score(y_te, pred_f, zero_division=0)))
            fold_recs.append(float(recall_score(y_te, pred_f, zero_division=0)))
            fold_f1s.append(float(f1_score(y_te, pred_f, zero_division=0)))
            try:
                fold_aucs.append(float(roc_auc_score(y_te, prob_f)))
            except ValueError:
                pass

        pooled_auc = float(roc_auc_score(y, oof_prob)) if len(np.unique(y)) > 1 else float("nan")
        results[model_key] = {
            "n_oof": int(len(y)),
            "pooled_accuracy": float(accuracy_score(y, oof_pred)),
            "pooled_precision": float(precision_score(y, oof_pred, zero_division=0)),
            "pooled_recall": float(recall_score(y, oof_pred, zero_division=0)),
            "pooled_f1": float(f1_score(y, oof_pred, zero_division=0)),
            "pooled_macro_precision": float(precision_score(y, oof_pred, average="macro", zero_division=0)),
            "pooled_macro_recall": float(recall_score(y, oof_pred, average="macro", zero_division=0)),
            "pooled_macro_f1": float(f1_score(y, oof_pred, average="macro", zero_division=0)),
            "pooled_auc": pooled_auc,
            "fold_mean": {
                "accuracy": float(np.mean(fold_accs)),
                "precision": float(np.mean(fold_precs)),
                "recall": float(np.mean(fold_recs)),
                "f1": float(np.mean(fold_f1s)),
                "auc": float(np.mean(fold_aucs)) if fold_aucs else float("nan"),
            },
            "fold_std": {
                "accuracy": float(np.std(fold_accs, ddof=1)) if len(fold_accs) > 1 else 0.0,
                "precision": float(np.std(fold_precs, ddof=1)) if len(fold_precs) > 1 else 0.0,
                "recall": float(np.std(fold_recs, ddof=1)) if len(fold_recs) > 1 else 0.0,
                "f1": float(np.std(fold_f1s, ddof=1)) if len(fold_f1s) > 1 else 0.0,
                "auc": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0,
            },
            "confusion_matrix": confusion_matrix(y, oof_pred).tolist(),
            "chosen_configs": chosen_configs,
        }

    return results


def sample_balanced_records(
    records: Sequence[Dict[str, Any]],
    key_fn,
    per_group: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Lấy mẫu phân tầng cân bằng theo nhóm để trực quan hóa không giám sát."""
    rng = np.random.default_rng(seed)
    groups: Dict[Any, List[Dict[str, Any]]] = {}
    for rec in records:
        g = key_fn(rec)
        groups.setdefault(g, []).append(rec)

    sampled: List[Dict[str, Any]] = []
    for g in sorted(groups.keys()):
        items = groups[g]
        take = min(per_group, len(items))
        chosen_idx = rng.choice(len(items), size=take, replace=False)
        for idx in sorted(chosen_idx.tolist()):
            sampled.append(items[idx])
    return sampled


def plot_unsupervised_figure(
    ds3_unsup: Dict[str, Any],
    ds3_labels: np.ndarray,
    cross_unsup: Dict[str, Any],
    cross_ds_labels: np.ndarray,
    cross_ds_names: Sequence[str],
    out_png: Path,
) -> None:
    """Xuất biểu đồ 4-panel PCA + t-SNE + K-Means chất lượng xuất bản."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 12, "axes.labelsize": 10.5})
    fig, axes = plt.subplots(2, 2, figsize=(16, 12.2), dpi=220)
    fig.suptitle(
        "Phân tích Học Không Giám sát trên Dữ liệu MRI Khối u Não: PCA, t-SNE & Phân cụm K-Means",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )

    # Panel (a): Phổ phương sai tích lũy PCA & Silhouette K-Means
    ax_a = axes[0, 0]
    cum_var = np.array(ds3_unsup["cumulative_variance_ratio"]) * 100.0
    comp_x = np.arange(1, len(cum_var) + 1)
    line1 = ax_a.plot(comp_x, cum_var, color="#1f6feb", lw=2.4, label="Phương sai tích lũy PCA (%)")
    ax_a.axhline(90.0, color="#6e7781", ls="--", lw=1.1, alpha=0.8)
    ax_a.axhline(95.0, color="#2da44e", ls=":", lw=1.2, alpha=0.9)
    n90 = ds3_unsup["n_comp_90pct"]
    n95 = ds3_unsup["n_comp_95pct"]
    ax_a.scatter([n90, n95], [cum_var[n90 - 1], cum_var[n95 - 1]], color=["#57606a", "#2da44e"], zorder=5, s=42)
    ax_a.annotate(
        f"90% tại {n90} PCs",
        xy=(n90, cum_var[n90 - 1]),
        xytext=(max(25, n90 - 52), min(110.0, cum_var[n90 - 1] + 10.5)),
        arrowprops={"arrowstyle": "->", "color": "#57606a", "lw": 1.0},
        fontsize=9.3,
        fontweight="bold",
        color="#24292f",
    )
    ax_a.annotate(
        f"95% tại {n95} PCs",
        xy=(n95, cum_var[n95 - 1]),
        xytext=(max(95, n95 - 62), min(113.0, cum_var[n95 - 1] + 12.0)),
        arrowprops={"arrowstyle": "->", "color": "#2da44e", "lw": 1.0},
        fontsize=9.3,
        fontweight="bold",
        color="#1a7f37",
    )
    ax_a.set_xlabel("Số thành phần chính PCA (Principal Components)")
    ax_a.set_ylabel("Phương sai giải thích tích lũy (%)", color="#1f6feb")
    ax_a.set_ylim(0, 122)
    ax_a.grid(True, linestyle="--", alpha=0.3)

    # Nhúng biểu đồ con (inset) cho K-Means Silhouette & NMI theo k in {2..8}
    ks = [r["k"] for r in ds3_unsup["kmeans_sweep"]]
    sils = [r["silhouette"] for r in ds3_unsup["kmeans_sweep"]]
    nmis = [r["nmi"] for r in ds3_unsup["kmeans_sweep"]]
    inset = ax_a.inset_axes([0.46, 0.14, 0.49, 0.42])
    inset.plot(ks, sils, marker="o", color="#d97706", lw=1.8, label="Silhouette")
    inset.plot(ks, nmis, marker="s", color="#8250df", lw=1.8, ls="--", label="NMI (vs GT)")
    inset.axvline(4, color="#cf222e", ls=":", lw=1.2)
    inset.set_title("Khảo sát K-Means (k = 2..8)", fontsize=9, fontweight="bold")
    inset.set_xlabel("Số cụm k", fontsize=8.5)
    inset.set_xticks(ks)
    inset.tick_params(labelsize=8)
    y_max_in = max(max(sils), max(nmis))
    inset.set_ylim(0, y_max_in * 1.42)
    inset.grid(True, ls=":", alpha=0.35)
    inset.legend(loc="upper right", fontsize=7.8, frameon=True)
    ax_a.set_title("(a) Phổ Phương sai PCA & Đánh giá Số cụm K-Means (BRISC 2025)", fontweight="bold")
    ax_a.legend(handles=line1, loc="upper left", frameon=True, fontsize=9.5)

    # Panel (b): PCA 2D theo 4 lớp bệnh lý trên BRISC 2025
    ax_b = axes[0, 1]
    palette_4 = ["#2da44e", "#cf222e", "#d97706", "#1f6feb"]
    pca_2d = ds3_unsup["pca_2d"]
    for idx, (cname, color) in enumerate(zip(CLASS_DISPLAY_4, palette_4)):
        m = ds3_labels == idx
        ax_b.scatter(
            pca_2d[m, 0], pca_2d[m, 1],
            c=color, s=18, alpha=0.62, edgecolors="none",
            label=f"{cname} (n={int(np.sum(m))})",
        )
    ax_b.set_xlabel(f"PC1 ({ds3_unsup['pc1_var'] * 100:.2f}% phương sai)")
    ax_b.set_ylabel(f"PC2 ({ds3_unsup['pc2_var'] * 100:.2f}% phương sai)")
    y_min_b, y_max_b = float(np.min(pca_2d[:, 1])), float(np.max(pca_2d[:, 1]))
    ax_b.set_ylim(y_min_b - 0.08 * (y_max_b - y_min_b), y_max_b + 0.25 * (y_max_b - y_min_b))
    ax_b.grid(True, linestyle="--", alpha=0.3)
    ax_b.legend(loc="upper right", ncol=2, fontsize=8.8, frameon=True, markerscale=1.5)
    ax_b.set_title("(b) Phép chiếu Tuyến tính PCA 2D theo 4 Lớp Bệnh lý (BRISC 2025)", fontweight="bold")

    # Panel (c): t-SNE 2D + Tâm cụm K-Means (k = 4) trên BRISC 2025
    ax_c = axes[1, 0]
    tsne_2d = ds3_unsup["tsne_2d"]
    clusters_k4 = ds3_unsup["primary_clusters"]
    for idx, (cname, color) in enumerate(zip(CLASS_DISPLAY_4, palette_4)):
        m = ds3_labels == idx
        ax_c.scatter(
            tsne_2d[m, 0], tsne_2d[m, 1],
            c=color, s=19, alpha=0.65, edgecolors="none",
            label=cname,
        )

    # Đánh dấu tâm hình học của 4 cụm K-Means trên không gian t-SNE
    for c_id in sorted(np.unique(clusters_k4)):
        cmask = clusters_k4 == c_id
        cx, cy = float(np.median(tsne_2d[cmask, 0])), float(np.median(tsne_2d[cmask, 1]))
        ax_c.scatter(
            [cx], [cy],
            c="#111827", marker="X", s=165, edgecolors="white", linewidths=1.4, zorder=7,
            label="Tâm cụm K-Means (k=4)" if c_id == 0 else None,
        )
        ax_c.annotate(
            f"C{c_id + 1}",
            xy=(cx, cy),
            xytext=(cx + 1.8, cy + 1.8),
            fontsize=8.8,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#111827", "alpha": 0.88},
            zorder=8,
        )

    k4_row = next((r for r in ds3_unsup["kmeans_sweep"] if r["k"] == 4), ds3_unsup["kmeans_sweep"][0])
    ax_c.text(
        0.02, 0.03,
        f"K-Means (k=4): Silhouette={k4_row['silhouette']:.3f} | NMI={k4_row['nmi']:.3f} | "
        f"ARI={k4_row['ari']:.3f} | Purity={k4_row['purity'] * 100:.1f}%",
        transform=ax_c.transAxes,
        fontsize=8.8,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#f6f8fa", "ec": "#d0d7de", "alpha": 0.94},
    )
    y_min_c, y_max_c = float(np.min(tsne_2d[:, 1])), float(np.max(tsne_2d[:, 1]))
    ax_c.set_ylim(y_min_c - 0.14 * (y_max_c - y_min_c), y_max_c + 0.25 * (y_max_c - y_min_c))
    ax_c.set_xlabel("t-SNE Dimension 1")
    ax_c.set_ylabel("t-SNE Dimension 2")
    ax_c.grid(True, linestyle="--", alpha=0.3)
    ax_c.legend(loc="upper right", ncol=2, fontsize=8.6, frameon=True, markerscale=1.4)
    ax_c.set_title("(c) Đa tạp Phi tuyến t-SNE 2D & Tâm Cụm K-Means (k = 4)", fontweight="bold")

    # Panel (d): t-SNE 2D Liên Bộ dữ liệu (Domain Shift DS1 - DS4)
    ax_d = axes[1, 1]
    ds_colors = ["#8250df", "#0969da", "#1a7f37", "#cf222e"]
    cross_tsne = cross_unsup["tsne_2d"]
    for idx, (ds_key, color) in enumerate(zip(cross_ds_names, ds_colors)):
        m = cross_ds_labels == idx
        disp = DATASET_DISPLAY.get(ds_key, ds_key)
        ax_d.scatter(
            cross_tsne[m, 0], cross_tsne[m, 1],
            c=color, s=20, alpha=0.66, edgecolors="none",
            label=f"{disp} (n={int(np.sum(m))})",
        )

    k4_cross = next((r for r in cross_unsup["kmeans_sweep"] if r["k"] == 4), cross_unsup["kmeans_sweep"][0])
    ax_d.text(
        0.02, 0.03,
        f"K-Means liên miền (k=4): NMI={k4_cross['nmi']:.3f} | ARI={k4_cross['ari']:.3f} | "
        f"Purity={k4_cross['purity'] * 100:.1f}% (Domain Shift)",
        transform=ax_d.transAxes,
        fontsize=8.4,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.28", "fc": "#fff8c5", "ec": "#d4a72c", "alpha": 0.94},
    )
    y_min_d, y_max_d = float(np.min(cross_tsne[:, 1])), float(np.max(cross_tsne[:, 1]))
    ax_d.set_ylim(y_min_d - 0.14 * (y_max_d - y_min_d), y_max_d + 0.27 * (y_max_d - y_min_d))
    ax_d.set_xlabel("t-SNE Dimension 1")
    ax_d.set_ylabel("t-SNE Dimension 2")
    ax_d.grid(True, linestyle="--", alpha=0.3)
    ax_d.legend(loc="upper right", ncol=1, fontsize=8.5, frameon=True, markerscale=1.4)
    ax_d.set_title("(d) Phân bố Liên Bộ dữ liệu DS1–DS4 trên Không gian t-SNE 2D", fontweight="bold")

    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.06, top=0.92, wspace=0.22, hspace=0.28)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def plot_ml_vs_vit_comparison(
    ds3_rows: Sequence[Dict[str, Any]],
    ds1_rows: Sequence[Dict[str, Any]],
    out_png: Path,
) -> None:
    """Xuất biểu đồ cột nhóm đối sánh Học máy Cổ điển (PCA+RF, PCA+SVM) vs ViT Baselines vs ViT-LoRA."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10.5})
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), dpi=220)
    fig.suptitle(
        "Đối sánh Mô hình Học máy Cổ điển (PCA + RF / SVM) với ViT Baseline & ViT-LoRA (PEFT)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    colors = ["#6e7781", "#0969da", "#d97706", "#cf222e", "#1a7f37"]

    # Panel (a): BRISC 2025 (4 lớp)
    ax0 = axes[0]
    metrics_ds3 = [
        ("accuracy", "Accuracy\n(4 lớp)"),
        ("macro_f1", "Macro F1\n(TB 4 lớp)"),
        ("macro_recall", "Macro Recall\n(TB 4 lớp)"),
        ("tumor_recall", "Tumor Recall\n(Độ nhạy Có u)"),
    ]
    x0 = np.arange(len(metrics_ds3))
    n_m0 = len(ds3_rows)
    width0 = 0.155
    for idx, row in enumerate(ds3_rows):
        vals = [float(row[mk]) * 100.0 for mk, _ in metrics_ds3]
        offset = (idx - (n_m0 - 1) / 2.0) * width0
        bars = ax0.bar(
            x0 + offset, vals, width=width0,
            color=colors[idx % len(colors)], edgecolor="white", linewidth=0.6,
            label=row["short_name"],
        )
        for b, v in zip(bars, vals):
            ax0.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 0.9,
                f"{v:.1f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", rotation=90,
            )

    ax0.axhline(95.0, color="#1a7f37", linestyle="--", linewidth=1.2, alpha=0.8, label="Ngưỡng Tumor Recall (95%)")
    ax0.set_xticks(x0)
    ax0.set_xticklabels([lbl for _, lbl in metrics_ds3], fontweight="bold")
    ax0.set_ylabel("Chỉ số Đánh giá (%)")
    ax0.set_ylim(50.0, 126.0)
    ax0.grid(axis="y", linestyle="--", alpha=0.32)
    ax0.legend(loc="upper left", ncol=2, fontsize=8.3, frameon=True)
    ax0.set_title("(a) Phân loại Đa lớp trên Dataset 3 — BRISC 2025 (4 Lớp)", fontweight="bold")

    # Panel (b): Dataset 1 Navoneel (5-Fold Stratified CV, n = 253)
    ax1 = axes[1]
    metrics_ds1 = [
        ("accuracy", "Accuracy\n(Nhị phân)"),
        ("tumor_f1", "Tumor F1\n(Lớp Có u)"),
        ("tumor_recall", "Tumor Recall\n(Độ nhạy Có u)"),
        ("tumor_auc", "Binary ROC-AUC\n(Có u / Không u)"),
    ]
    x1 = np.arange(len(metrics_ds1))
    n_m1 = len(ds1_rows)
    width1 = 0.155
    for idx, row in enumerate(ds1_rows):
        vals = [
            float(row[mk]) * 100.0 if row.get(mk) is not None and not np.isnan(float(row[mk])) else 0.0
            for mk, _ in metrics_ds1
        ]
        offset = (idx - (n_m1 - 1) / 2.0) * width1
        bars = ax1.bar(
            x1 + offset, vals, width=width1,
            color=colors[idx % len(colors)], edgecolor="white", linewidth=0.6,
            label=row["short_name"],
        )
        for b, v, (mk, _) in zip(bars, vals, metrics_ds1):
            raw_v = row.get(mk)
            if raw_v is None or np.isnan(float(raw_v)):
                ax1.text(
                    b.get_x() + b.get_width() / 2.0,
                    52.0,
                    "N/A",
                    ha="center", va="bottom", fontsize=7.4, color="#57606a", rotation=90,
                )
            else:
                ax1.text(
                    b.get_x() + b.get_width() / 2.0,
                    b.get_height() + 0.9,
                    f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", rotation=90,
                )

    ax1.axhline(95.0, color="#1a7f37", linestyle="--", linewidth=1.2, alpha=0.8, label="Ngưỡng Tumor Recall (95%)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in metrics_ds1], fontweight="bold")
    ax1.set_ylabel("Chỉ số Đánh giá (%)")
    ax1.set_ylim(50.0, 126.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.32)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.3, frameon=True)
    ax1.set_title("(b) Sàng lọc Nhị phân 5-Fold CV trên Dataset 1 — Navoneel (n = 253)", fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def _binary_stats_from_counts(tn: int, fp: int, fn: int, tp: int) -> Dict[str, float]:
    """Tính đồng thời bộ chỉ số lớp dương (Tumor) và trung bình đều 2 lớp (Macro) từ TN, FP, FN, TP."""
    p1 = tp / max(tp + fp, 1)
    r1 = tp / max(tp + fn, 1)
    f1_1 = 2.0 * p1 * r1 / max(p1 + r1, 1e-12)

    p0 = tn / max(tn + fn, 1)
    r0 = tn / max(tn + fp, 1)
    f1_0 = 2.0 * p0 * r0 / max(p0 + r0, 1e-12)

    return {
        "tumor_precision": float(p1),
        "tumor_recall": float(r1),
        "tumor_f1": float(f1_1),
        "macro_precision": float(0.5 * (p0 + p1)),
        "macro_recall": float(0.5 * (r0 + r1)),
        "macro_f1": float(0.5 * (f1_0 + f1_1)),
    }


def load_reference_vit_metrics(repo_root: Path) -> Dict[str, Dict[str, Any]]:
    """Đọc các chỉ số thực nghiệm chuẩn của ViT Baseline (Tuần 2) và ViT-LoRA (Tuần 3) trong repo."""
    refs: Dict[str, Dict[str, Any]] = {}

    # 1. BRISC 2025 Linear Probing (Tuần 2)
    lp_p = repo_root / "reports/tuan2/brisc2025/classification/vit_linear_probe_metrics.json"
    if lp_p.exists():
        d = json.loads(lp_p.read_text(encoding="utf-8-sig"))
        cm = np.array(d["confusion_matrix"], dtype=int)
        # Thứ tự lớp alphabet trong sklearn report: [glioma(0), meningioma(1), no_tumor(2), pituitary(3)]
        tn = int(cm[2, 2])
        fp = int(np.sum(cm[2, :]) - tn)
        fn = int(np.sum(cm[:, 2]) - tn)
        tp = int(np.sum(cm) - tn - fp - fn)
        b_lp = _binary_stats_from_counts(tn, fp, fn, tp)
        refs["ds3_vit_linear_probe"] = {
            "n_test": int(np.sum(cm)),
            "accuracy": float(d["accuracy"]),
            "macro_precision": float(d["macro_precision"]),
            "macro_recall": float(d["macro_recall"]),
            "macro_f1": float(d["macro_f1"]),
            "macro_auc": None,
            "tumor_precision": b_lp["tumor_precision"],
            "tumor_recall": b_lp["tumor_recall"],
            "tumor_f1": b_lp["tumor_f1"],
            "tumor_auc": None,
            "trainable_params": "772 (~0.01%)",
        }

    # 2. BRISC 2025 Full Fine-tuning (Tuần 2)
    ft_p = repo_root / "reports/tuan2/brisc2025/classification/vit_full_finetune_metrics.json"
    if ft_p.exists():
        d = json.loads(ft_p.read_text(encoding="utf-8-sig"))
        cm = np.array(d["confusion_matrix"], dtype=int)
        tn = int(cm[2, 2])
        fp = int(np.sum(cm[2, :]) - tn)
        fn = int(np.sum(cm[:, 2]) - tn)
        tp = int(np.sum(cm) - tn - fp - fn)
        b_ft = _binary_stats_from_counts(tn, fp, fn, tp)
        refs["ds3_vit_full_ft"] = {
            "n_test": int(np.sum(cm)),
            "accuracy": float(d["accuracy"]),
            "macro_precision": float(d["macro_precision"]),
            "macro_recall": float(d["macro_recall"]),
            "macro_f1": float(d["macro_f1"]),
            "macro_auc": None,
            "tumor_precision": b_ft["tumor_precision"],
            "tumor_recall": b_ft["tumor_recall"],
            "tumor_f1": b_ft["tumor_f1"],
            "tumor_auc": None,
            "trainable_params": "5.50M (100%)",
        }

    # 3. BRISC 2025 ViT-LoRA r=8 (Tuần 3)
    lora3_p = repo_root / "reports/tuan3/vit_lora_hai/tuan3_multiclass_test_metrics.json"
    if lora3_p.exists():
        d = json.loads(lora3_p.read_text(encoding="utf-8-sig"))
        det = d["detection"]
        refs["ds3_vit_lora"] = {
            "n_test": int(d["n"]),
            "accuracy": float(d["accuracy"]),
            "macro_precision": float(d["precision"]),
            "macro_recall": float(d["recall"]),
            "macro_f1": float(d["f1"]),
            "macro_auc": float(d["auc"]),
            "tumor_precision": float(det["precision"]),
            "tumor_recall": float(det["recall"]),
            "tumor_f1": float(det["f1"]),
            "tumor_auc": float(det["auc"]),
            "trainable_params": "0.80M (0.92%, LoRA r=8)",
        }

    # 4. DS1 Navoneel 5-Fold CV ViT Baseline (Tuần 2) + Binary ROC-AUC tính từ OOF predictions
    ds1_sum_p = repo_root / "reports/tuan2/vit_baseline/ds1/summary.json"
    if ds1_sum_p.exists():
        d = json.loads(ds1_sum_p.read_text(encoding="utf-8-sig"))
        for mode_k, ref_k, params_s in [
            ("linear_probe", "ds1_vit_linear_probe", "386 (~0.01%)"),
            ("full_finetune", "ds1_vit_full_ft", "5.50M (100%)"),
        ]:
            pooled = d[mode_k]["pooled_test"]
            cm = pooled["confusion_matrix"]
            b_stats = _binary_stats_from_counts(int(cm[0][0]), int(cm[0][1]), int(cm[1][0]), int(cm[1][1]))
            pred_csv = repo_root / f"reports/tuan2/vit_baseline/ds1/{mode_k}_predictions.csv"
            auc_val: Optional[float] = None
            if pred_csv.exists():
                with pred_csv.open("r", encoding="utf-8-sig") as fh:
                    rows = list(csv.DictReader(fh))
                prob_col = "p_tumor" if (rows and "p_tumor" in rows[0]) else ("prob_tumor" if (rows and "prob_tumor" in rows[0]) else None)
                if rows and prob_col is not None:
                    yt = np.array([1 if r["true_label"] == "tumor" else 0 for r in rows], dtype=int)
                    yp = np.array([float(r[prob_col]) for r in rows], dtype=float)
                    auc_val = float(roc_auc_score(yt, yp))
            refs[ref_k] = {
                "n_oof": 253,
                "accuracy": float(pooled["accuracy"]),
                "macro_precision": b_stats["macro_precision"],
                "macro_recall": b_stats["macro_recall"],
                "macro_f1": b_stats["macro_f1"],
                "tumor_precision": float(pooled["precision"]),
                "tumor_recall": float(pooled["tumor_recall"]),
                "tumor_f1": float(pooled["f1"]),
                "tumor_auc": auc_val,
                "trainable_params": params_s,
            }

    # 5. DS1 Navoneel 5-Fold CV ViT-LoRA + Threshold Moving (Tuần 3)
    ds1_lora_p = repo_root / "reports/tuan3/vit_lora_huy/results/ds1/cv_summary.json"
    if ds1_lora_p.exists():
        d = json.loads(ds1_lora_p.read_text(encoding="utf-8-sig"))
        det_sel = d["detection_selected_pooled"]
        cls_p = d["classification_pooled"]
        tp, tn, fp, fn = int(det_sel["tp"]), int(det_sel["tn"]), int(det_sel["fp"]), int(det_sel["fn"])
        b_lora = _binary_stats_from_counts(tn, fp, fn, tp)
        refs["ds1_vit_lora"] = {
            "n_oof": int(d["n_oof_images"]),
            "accuracy": float(det_sel["accuracy"]),
            "macro_precision": b_lora["macro_precision"],
            "macro_recall": b_lora["macro_recall"],
            "macro_f1": b_lora["macro_f1"],
            "tumor_precision": b_lora["tumor_precision"],
            "tumor_recall": b_lora["tumor_recall"],
            "tumor_f1": b_lora["tumor_f1"],
            "tumor_auc": float(cls_p["auc"]),
            "trainable_params": "0.30M (0.34%, LoRA r=8)",
        }

    return refs


def write_markdown_report(
    out_md: Path,
    ds3_unsup: Dict[str, Any],
    cross_unsup: Dict[str, Any],
    ds3_ml: Dict[str, Dict[str, Any]],
    ds1_ml: Dict[str, Dict[str, Any]],
    ds3_table: Sequence[Dict[str, Any]],
    ds1_table: Sequence[Dict[str, Any]],
    feature_mode: str,
) -> None:
    """Xuất báo cáo tổng hợp phân tích không giám sát (PCA, t-SNE, K-Means) & đối sánh ML cổ điển vs ViT."""
    k4_ds3 = next((r for r in ds3_unsup["kmeans_sweep"] if r["k"] == 4), ds3_unsup["kmeans_sweep"][0])
    k2_ds3 = next((r for r in ds3_unsup["kmeans_sweep"] if r["k"] == 2), ds3_unsup["kmeans_sweep"][0])
    k4_cross = next((r for r in cross_unsup["kmeans_sweep"] if r["k"] == 4), cross_unsup["kmeans_sweep"][0])

    rf3 = ds3_ml["pca_rf"]
    svm3 = ds3_ml["pca_svm"]
    rf1 = ds1_ml["pca_rf"]
    svm1 = ds1_ml["pca_svm"]

    def _fmt_pct(v: Any) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        return f"{float(v) * 100:.2f}%"

    lines = [
        "# Báo cáo Phân tích Không Giám sát (`PCA`, `t-SNE`, `K-Means`) & Đối sánh Học máy Cổ điển (`PCA + SVM / Random Forest`) với `ViT` và `ViT-LoRA`",
        "",
        "## 1. Thiết kế Đặc trưng Ảnh MRI & Quy trình Chống Rò rỉ Dữ liệu",
        f"- **Chế độ biểu diễn đầu vào (`feature_mode = {feature_mode}`):** Mỗi lát cắt MRI sau tiền xử lý cắt hộp sọ (`Skull Cropping`) và cân bằng tương phản cục bộ (`CLAHE`) được trích xuất thành vector **`{ds3_unsup['n_raw_features']}` đặc trưng bức xạ - hình thái học**, bao gồm:",
        "  1. Lưới cường độ không gian `24×24` (`576` chiều) nắm bắt cấu trúc giải phẫu tổng thể.",
        "  2. Thống kê mô-men bậc cao (`Mean, Std, Skewness, Kurtosis, Entropy`), phân vị cường độ và phân bố theo 4 góc phần tư, vùng lõi nhu mô, vành màng não ngoại vi và vùng hố yên (`32` chiều).",
        "  3. Đặc trưng **bất đối xứng hai bán cầu não trái – phải** (`16` chiều) — dấu hiệu thần kinh học quan trọng khi khối u làm biến dạng đường giữa hoặc tăng tín hiệu khu trú một bên.",
        "  4. Histogram hướng gradient `Sobel` (`HOG 2×2×8`), năng lượng biên và độ sắc nét bậc hai `Laplacian` (`52` chiều) cùng chênh lệch liên kênh đa xung `[FLAIR, T1ce, T2]` (`6` chiều).",
        "- **Nguyên tắc không rò rỉ dữ liệu (`Zero Data Leakage`):** Bộ chuẩn hóa `StandardScaler` và phép chiếu `PCA` luôn được khớp (`fit`) **chỉ trên tập `Train`** (hoặc `Inner-Train` trong từng Fold của `5-Fold CV`), sau đó mới chiếu (`transform`) sang tập `Validation` và `Test`.",
        "",
        "---",
        "",
        "## 2. Kết quả Học Không Giám sát: Giảm chiều (`PCA`, `t-SNE`) & Phân cụm (`K-Means`)",
        "",
        "### 2.1. Phổ Phương sai Giải thích của `PCA` trên `BRISC 2025` (`n = " + str(ds3_unsup["n_samples"]) + "` mẫu cân bằng 4 lớp)",
        f"- Hai trục chính đầu tiên giải thích **`PC1 = {ds3_unsup['pc1_var'] * 100:.2f}%`** và **`PC2 = {ds3_unsup['pc2_var'] * 100:.2f}%`** phương sai toàn cục.",
        f"- Chỉ cần **`{ds3_unsup['n_comp_80pct']}` thành phần chính** để giữ lại `80%` thông tin, **`{ds3_unsup['n_comp_90pct']}` thành phần** để giữ lại `90%` thông tin, và **`{ds3_unsup['n_comp_95pct']}` thành phần** để bảo toàn `95%` phương sai (nén chiều từ `{ds3_unsup['n_raw_features']}` xuống `{ds3_unsup['n_comp_95pct']}` chiều, giảm **`{(1.0 - ds3_unsup['n_comp_95pct'] / ds3_unsup['n_raw_features']) * 100:.1f}%`** số chiều nhiễu dư thừa).",
        "",
        "### 2.2. Phân cụm `K-Means` & Trực quan hóa Đa tạp `t-SNE`",
        "",
        "| Thực nghiệm Không Giám sát | Số cụm `k` | Silhouette Score | Davies-Bouldin (↓) | NMI (so với nhãn thực) | ARI | Cluster Purity |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| `BRISC 2025` (Tách Nhị phân Có u / Không u) | `2` | `{k2_ds3['silhouette']:.4f}` | `{k2_ds3['davies_bouldin']:.4f}` | `{k2_ds3['nmi']:.4f}` | `{k2_ds3['ari']:.4f}` | `{k2_ds3['purity'] * 100:.2f}%` |",
        f"| `BRISC 2025` (4 Lớp: `No Tumor, Glioma, Meningioma, Pituitary`) | `4` | `{k4_ds3['silhouette']:.4f}` | `{k4_ds3['davies_bouldin']:.4f}` | `{k4_ds3['nmi']:.4f}` | `{k4_ds3['ari']:.4f}` | `{k4_ds3['purity'] * 100:.2f}%` |",
        f"| Liên bộ dữ liệu `DS1 – DS4` (Đo mức độ lệch miền `Domain Shift`) | `4` | `{k4_cross['silhouette']:.4f}` | `{k4_cross['davies_bouldin']:.4f}` | `{k4_cross['nmi']:.4f}` | `{k4_cross['ari']:.4f}` | `{k4_cross['purity'] * 100:.2f}%` |",
        "",
        "**Nhận xét học thuật từ trực quan hóa [fig4_unsupervised_pca_tsne_kmeans.png](../../../image/tuan1/fig4_unsupervised_pca_tsne_kmeans.png):**",
        "1. **Giới hạn của phép chiếu tuyến tính 2D (`PCA 2D`):** Trên mặt phẳng `(PC1, PC2)`, nhóm `Pituitary` và `No Tumor` bắt đầu tách xu hướng nhưng `Glioma` và `Meningioma` còn chồng lấn mạnh do biến thiên góc cắt (`Axial / Coronal / Sagittal`) chiếm phương sai lớn hơn tổn thương cục bộ.",
        "2. **Cấu trúc đa tạp phi tuyến (`t-SNE 2D`):** Phép nhúng `t-SNE` tách rõ các cụm con theo giải phẫu và bệnh lý; đặc biệt trên biểu đồ liên bộ dữ liệu `DS1–DS4`, lát cắt 3 kênh `[FLAIR, T1ce, T2]` của `BraTS2020 (DS4)` tạo thành một miền phân bố tách biệt hoàn toàn khỏi ảnh 2D đơn kênh `DS1–DS3` (`Purity = " + f"{k4_cross['purity'] * 100:.2f}%" + "`), chứng minh trực quan hiện tượng **Domain Shift** và lý giải vì sao cần tinh chỉnh thích nghi miền bằng **`ViT-LoRA` + `MedSAM-LoRA`**.",
        "",
        "---",
        "",
        "## 3. Lý giải Lựa chọn Thước đo & Quy ước Phân biệt Tránh Nhầm lẫn",
        "- **`Tumor Recall / Sensitivity` (Độ nhạy phát hiện có u — mục tiêu lâm sàng `> 95%`):** Tính trên bài toán nhị phân **Có u vs. Không u** ($P(\\text{Tumor}) = 1 - P(\\text{No Tumor})$). Bỏ sót ca có u (`False Negative`) làm mất cơ hội điều trị sớm và khiến Nhánh 2 (`MedSAM-LoRA`) không bao giờ được gọi.",
        "- **`Macro Recall` & `Macro F1-Score` (Trung bình cộng đều các lớp):** Trên `BRISC 2025` (`4` lớp: `No Tumor, Glioma, Meningioma, Pituitary`), `Macro Recall` và `Macro F1` đo năng lực phân biệt **đúng tên từng loại u** (khắt khe hơn `Tumor Recall`). Trên `DS1` (`2` lớp), cần phân biệt rõ **`Tumor F1 / Tumor Precision`** (chỉ tính trên lớp dương `Có u`) với **`Macro F1 / Macro Recall`** (trung bình đều cả 2 lớp `Không u` và `Có u`).",
        "- **`Macro ROC-AUC (OvR, 4 lớp)` vs. `Binary ROC-AUC (Có u / Không u)`:** Đo khả năng phân tách xác suất độc lập ngưỡng quyết định, làm cơ sở cho kỹ thuật **Threshold Moving** ($\\tau \\in [0.35, 0.40]$).",
        "- **`Box IoU` (Nhánh 1) vs. `Mask Dice`, `Mask IoU` & `HD95` (Nhánh 2):** `Box IoU` đo độ khớp **khung chữ nhật** `[x1, y1, x2, y2]` tự sinh; trong khi `Mask Dice` và `Mask IoU` đo độ chồng lấp **diện tích pixel khối u**, còn `HD95` (px) kiểm soát **sai số đường viền** phục vụ phẫu thuật/xạ trị.",
        "",
        "---",
        "",
        "## 4. Bảng Đối sánh Định lượng: `PCA + Random Forest` & `PCA + SVM (RBF)` vs. `ViT` & `ViT-LoRA`",
        "",
        "### 4.1. Phân loại Đa lớp trên Dataset 3 — `BRISC 2025` (4 Lớp Bệnh lý)",
        f"- Cấu hình tối ưu chọn trên tập `Val (n = 900)` không rò rỉ:",
        f"  - **`PCA + Random Forest`:** `{rf3['best_pca_components']}` thành phần chính (`{rf3['pca_variance_retained'] * 100:.1f}%` phương sai), `n_estimators = {rf3['best_params']['n_estimators']}`, `max_depth = {rf3['best_params']['max_depth']}` (thời gian huấn luyện `{rf3['train_sec']:.2f}s`).",
        f"  - **`PCA + SVM (RBF)`:** `{svm3['best_pca_components']}` thành phần chính (`{svm3['pca_variance_retained'] * 100:.1f}%` phương sai), `C = {svm3['best_params']['C']}`, `gamma = 'scale'` (thời gian huấn luyện `{svm3['train_sec']:.2f}s`).",
        "",
        "| Mô hình / Phương pháp | Nhóm Mô hình | Tham số Khả huấn | Tập Test (`n`) | Accuracy (4 lớp) | Macro Precision (4 lớp) | Macro Recall (4 lớp) | Macro F1 (4 lớp) | Tumor Recall (Độ nhạy Có u) | Macro ROC-AUC (OvR) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in ds3_table:
        lines.append(
            f"| **{r['model']}** | {r['family']} | `{r['trainable_params']}` | `{r['n_test']}` | "
            f"`{_fmt_pct(r['accuracy'])}` | `{_fmt_pct(r['macro_precision'])}` | `{_fmt_pct(r['macro_recall'])}` | "
            f"`{_fmt_pct(r['macro_f1'])}` | **`{_fmt_pct(r['tumor_recall'])}`** | `{_fmt_pct(r['macro_auc'])}` |"
        )

    lines.extend(
        [
            "",
            "### 4.2. Sàng lọc Nhị phân `5-Fold Stratified CV` trên Dataset 1 — `Navoneel` (`n = 253`, Có u / Không u)",
            f"- Trên dữ liệu ít mẫu (`253` ảnh: `155` Có u, `98` Không u), bảng dưới báo cáo tường minh bộ chỉ số của **lớp dương (`Tumor`)** cùng **`Macro Recall (2 lớp = Balanced Accuracy)`** để không nhầm với chỉ số đa lớp ở Bảng 4.1.",
            "",
            "| Mô hình / Phương pháp (5-Fold CV) | Nhóm Mô hình | Tham số Khả huấn | Accuracy (Nhị phân) | Tumor Precision (Có u) | Tumor Recall (Độ nhạy Có u) | Tumor F1 (Có u) | Macro Recall (TB 2 lớp) | Binary ROC-AUC |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for r in ds1_table:
        lines.append(
            f"| **{r['model']}** | {r['family']} | `{r['trainable_params']}` | "
            f"`{_fmt_pct(r['accuracy'])}` | `{_fmt_pct(r['tumor_precision'])}` | **`{_fmt_pct(r['tumor_recall'])}`** | "
            f"`{_fmt_pct(r['tumor_f1'])}` | `{_fmt_pct(r['macro_recall'])}` | `{_fmt_pct(r['tumor_auc'])}` |"
        )

    def _find_row(table: Sequence[Dict[str, Any]], key_sub: str) -> Optional[Dict[str, Any]]:
        for r in table:
            if key_sub in str(r.get("short_name", "")).lower():
                return r
        return None

    ds3_lp = _find_row(ds3_table, "linear probe")
    ds3_ft = _find_row(ds3_table, "full fine-tune")
    ds3_lora = _find_row(ds3_table, "vit-lora")
    ds1_lp = _find_row(ds1_table, "linear probe")
    ds1_lora = _find_row(ds1_table, "vit-lora")

    lp3_str = _fmt_pct(ds3_lp["accuracy"]) if ds3_lp else "N/A"
    ft3_str = _fmt_pct(ds3_ft["accuracy"]) if ds3_ft else "N/A"
    lp1_str = _fmt_pct(ds1_lp["accuracy"]) if ds1_lp else "N/A"
    lora3_line = (
        f"`{_fmt_pct(ds3_lora['accuracy'])}` Accuracy, `{_fmt_pct(ds3_lora['macro_recall'])}` Macro Recall, "
        f"`{_fmt_pct(ds3_lora['macro_f1'])}` Macro F1, `{_fmt_pct(ds3_lora['tumor_recall'])}` Tumor Recall "
        f"(`Macro ROC-AUC = {_fmt_pct(ds3_lora['macro_auc'])}`)"
        if ds3_lora else "kết quả ViT-LoRA tham chiếu trên BRISC 2025"
    )
    lora1_line = (
        f"`{_fmt_pct(ds1_lora['tumor_recall'])}` Tumor Recall (`Binary ROC-AUC = {_fmt_pct(ds1_lora['tumor_auc'])}`)"
        if ds1_lora else "kết quả ViT-LoRA tham chiếu trên DS1"
    )

    lines.extend(
        [
            "",
            "### 4.3. Thảo luận & Kết luận Thực nghiệm (Biểu đồ [fig_classical_ml_vs_vit_comparison.png](../../../image/tuan2/fig_classical_ml_vs_vit_comparison.png))",
            f"1. **Hiệu quả đáng ghi nhận của Học máy Cổ điển kết hợp giảm chiều (`PCA + SVM RBF`):** Khi kết hợp đặc trưng bức xạ - bất đối xứng bán cầu với `PCA` và hạt nhân phi tuyến `RBF`, `PCA + SVM` đạt **`{_fmt_pct(svm3['accuracy'])}`** Accuracy (`Macro Recall = {_fmt_pct(svm3['macro_recall'])}`, `Tumor Recall = {_fmt_pct(svm3['tumor_recall'])}`) trên tập Test `BRISC 2025 (n = {svm3['n']})` chỉ sau `{svm3['train_sec']:.2f}` giây huấn luyện CPU — so với `ViT Linear Probing` (`{lp3_str}`) và `ViT Full Fine-tuning` (`{ft3_str}`) ở Tuần 2, đồng thời đạt `{_fmt_pct(svm1['pooled_accuracy'])}` trên `DS1` (so với `ViT Linear Probing` `{lp1_str}`).",
            "2. **Giới hạn cấu trúc của `PCA + SVM / Random Forest`:** Các mô hình cổ điển chỉ dự đoán nhãn toàn ảnh (`Image-level Label`) dựa trên thống kê nén toàn cục nên đánh mất tương quan không gian tầm xa giữa các patch và **không thể sinh bản đồ chú ý hay hồi quy hộp giới hạn (`Bounding Box`)** để dẫn đường tự động cho `MedSAM` ở Nhánh 2.",
            f"3. **Ưu thế toàn diện của `ViT-LoRA (r = 8)`:** Tinh chỉnh `< 1%` tham số trên các tầng Self-Attention giúp `ViT-LoRA` đạt **{lora3_line}** trên `BRISC 2025` và **{lora1_line}** trên `DS1 (5-Fold CV)`, đồng thời cung cấp trực tiếp `Hybrid Prompt` cho `MedSAM-LoRA`.",
            "",
        ]
    )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chạy phân tích PCA + t-SNE + K-Means và đối sánh PCA + SVM/RF vs ViT / ViT-LoRA."
    )
    parser.add_argument("--repo-root", type=str, default=".", help="Thư mục gốc của repository.")
    parser.add_argument(
        "--feature-mode",
        type=str,
        choices=["radiomic", "vit_cls"],
        default="radiomic",
        help="Chế độ trích xuất đặc trưng: 'radiomic' (682 chiều, mặc định nhanh trên CPU) hoặc 'vit_cls'.",
    )
    parser.add_argument(
        "--unsupervised-per-class",
        type=int,
        default=400,
        help="Số mẫu tối đa mỗi lớp bệnh lý trên BRISC 2025 cho phân tích PCA/t-SNE/K-Means.",
    )
    parser.add_argument(
        "--cross-ds-per-dataset",
        type=int,
        default=250,
        help="Số mẫu tối đa mỗi bộ dữ liệu (DS1-DS4) cho phân tích t-SNE liên miền.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="reports/tuan2/unsupervised_ml_baselines",
        help="Thư mục lưu bảng số liệu (.csv, .json) và báo cáo (.md).",
    )
    parser.add_argument(
        "--fig-unsup",
        type=str,
        default="image/tuan1/fig4_unsupervised_pca_tsne_kmeans.png",
        help="Đường dẫn lưu biểu đồ 4-panel PCA + t-SNE + K-Means.",
    )
    parser.add_argument(
        "--fig-ml",
        type=str,
        default="image/tuan2/fig_classical_ml_vs_vit_comparison.png",
        help="Đường dẫn lưu biểu đồ đối sánh PCA + RF/SVM vs ViT / ViT-LoRA.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Hạt giống ngẫu nhiên tái lập kết quả.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    out_dir = repo_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    print("[1/5] Đọc metadata chuẩn hóa của 4 bộ dữ liệu MRI (DS1 - DS4)...", flush=True)
    ds1_recs = json.loads((repo_root / "dataset/ds1_annotations.json").read_text(encoding="utf-8-sig"))
    ds2_recs = json.loads((repo_root / "dataset/ds2_annotations.json").read_text(encoding="utf-8-sig"))
    ds3_recs = json.loads((repo_root / "dataset/ds3_annotations.json").read_text(encoding="utf-8-sig"))
    ds4_recs = json.loads((repo_root / "dataset/brats2020_annotations.json").read_text(encoding="utf-8-sig"))

    print(f"[2/5] Trích xuất đặc trưng ({args.feature_mode}) trên toàn bộ DS3 BRISC 2025 (n={len(ds3_recs)}) và DS1 (n={len(ds1_recs)})...", flush=True)
    X_ds3_all = extract_features_from_records(ds3_recs, repo_root, feature_mode=args.feature_mode)
    y_ds3_all = np.array([int(r["sub_class_label"]) for r in ds3_recs], dtype=int)
    splits_ds3 = np.array([str(r["split"]) for r in ds3_recs])

    X_ds1_all = extract_features_from_records(ds1_recs, repo_root, feature_mode=args.feature_mode)
    y_ds1_all = np.array([int(r["has_tumor"]) for r in ds1_recs], dtype=int)
    folds_ds1 = np.array([int(r["fold"]) for r in ds1_recs], dtype=int)

    # Lấy mẫu cân bằng trên DS3 cho trực quan hóa PCA / t-SNE / K-Means
    rng = np.random.default_rng(args.seed)
    unsup_indices: List[int] = []
    for c_idx in range(4):
        cand = np.where(y_ds3_all == c_idx)[0]
        take = min(args.unsupervised_per_class, len(cand))
        chosen = rng.choice(cand, size=take, replace=False)
        unsup_indices.extend(sorted(chosen.tolist()))

    X_ds3_unsup = X_ds3_all[unsup_indices]
    y_ds3_unsup = y_ds3_all[unsup_indices]

    print(f"[3/5] Chạy PCA, t-SNE & K-Means trên BRISC 2025 (n={len(unsup_indices)}) và liên miền DS1-DS4...")
    ds3_unsup_res = run_unsupervised_core(
        X_ds3_unsup,
        y_ds3_unsup,
        k_values=(2, 3, 4, 5, 6, 7, 8),
        primary_k=4,
        seed=args.seed,
    )

    # Lấy mẫu liên bộ dữ liệu DS1 - DS4
    cross_names = ["navoneel", "indk214", "brisc2025", "brats2020"]
    cross_X_parts: List[np.ndarray] = []
    cross_y_parts: List[np.ndarray] = []

    for ds_idx, (ds_key, recs_pool, pre_X) in enumerate(
        [
            ("navoneel", ds1_recs, X_ds1_all),
            ("indk214", ds2_recs, None),
            ("brisc2025", ds3_recs, X_ds3_all),
            ("brats2020", ds4_recs, None),
        ]
    ):
        take = min(args.cross_ds_per_dataset, len(recs_pool))
        chosen_idx = sorted(rng.choice(len(recs_pool), size=take, replace=False).tolist())
        if pre_X is not None:
            part_X = pre_X[chosen_idx]
        else:
            sampled_recs = [recs_pool[i] for i in chosen_idx]
            part_X = extract_features_from_records(sampled_recs, repo_root, feature_mode=args.feature_mode)
        cross_X_parts.append(part_X)
        cross_y_parts.append(np.full(take, ds_idx, dtype=int))

    X_cross = np.concatenate(cross_X_parts, axis=0)
    y_cross = np.concatenate(cross_y_parts, axis=0)
    cross_unsup_res = run_unsupervised_core(
        X_cross,
        y_cross,
        k_values=(2, 3, 4, 5, 6),
        primary_k=4,
        seed=args.seed,
    )

    fig_unsup_path = repo_root / args.fig_unsup
    plot_unsupervised_figure(
        ds3_unsup=ds3_unsup_res,
        ds3_labels=y_ds3_unsup,
        cross_unsup=cross_unsup_res,
        cross_ds_labels=y_cross,
        cross_ds_names=cross_names,
        out_png=fig_unsup_path,
    )

    # Lưu CSV phương sai PCA & khảo sát K-Means
    with (out_dir / "pca_variance_curve.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["component", "explained_variance_ratio", "cumulative_variance_ratio"])
        for idx, (ev, cev) in enumerate(
            zip(ds3_unsup_res["explained_variance_ratio"], ds3_unsup_res["cumulative_variance_ratio"]), start=1
        ):
            writer.writerow([idx, f"{ev:.6f}", f"{cev:.6f}"])

    with (out_dir / "kmeans_sweep.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["scope", "k", "inertia", "silhouette", "davies_bouldin", "ari", "nmi", "purity"]
        )
        writer.writeheader()
        for r in ds3_unsup_res["kmeans_sweep"]:
            writer.writerow({"scope": "brisc2025_4class", **r})
        for r in cross_unsup_res["kmeans_sweep"]:
            writer.writerow({"scope": "cross_dataset_ds1_ds4", **r})

    unsup_json = {
        "feature_mode": args.feature_mode,
        "brisc2025": {
            k: v for k, v in ds3_unsup_res.items() if k not in ("pca_2d", "tsne_2d", "primary_clusters")
        },
        "cross_dataset_ds1_ds4": {
            k: v for k, v in cross_unsup_res.items() if k not in ("pca_2d", "tsne_2d", "primary_clusters")
        },
    }
    (out_dir / "unsupervised_summary.json").write_text(
        json.dumps(unsup_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("[4/5] Huấn luyện & đánh giá PCA + Random Forest và PCA + SVM (RBF) trên DS3 (Test n=900) & DS1 (5-Fold CV n=253)...")
    tr_m = splits_ds3 == "train"
    va_m = splits_ds3 == "val"
    te_m = splits_ds3 == "test"
    ds3_ml_res = train_and_eval_pca_ml_multiclass(
        X_ds3_all[tr_m], y_ds3_all[tr_m],
        X_ds3_all[va_m], y_ds3_all[va_m],
        X_ds3_all[te_m], y_ds3_all[te_m],
        pca_dims=(64, 128),
        seed=args.seed,
    )
    ds1_ml_res = run_ds1_5fold_cv_pca_ml(
        X_ds1_all, y_ds1_all, folds_ds1,
        pca_dims=(32, 64),
        seed=args.seed,
    )

    print("[5/5] Tổng hợp bảng đối sánh với ViT Baseline (Tuần 2) & ViT-LoRA (Tuần 3) và xuất biểu đồ...")
    refs = load_reference_vit_metrics(repo_root)

    rf3, svm3 = ds3_ml_res["pca_rf"], ds3_ml_res["pca_svm"]
    ds3_table: List[Dict[str, Any]] = [
        {
            "dataset": "BRISC 2025 (4-Class)",
            "eval_task": "multiclass_4class",
            "model": f"PCA ({rf3['best_pca_components']}) + Random Forest",
            "short_name": "PCA + Random Forest",
            "family": "Classical ML",
            "trainable_params": f"{rf3['best_params']['n_estimators']} trees",
            "n_test": rf3["n"],
            "accuracy": rf3["accuracy"],
            "macro_precision": rf3["macro_precision"],
            "macro_recall": rf3["macro_recall"],
            "macro_f1": rf3["macro_f1"],
            "macro_auc": rf3["macro_auc"],
            "tumor_precision": rf3["tumor_precision"],
            "tumor_recall": rf3["tumor_recall"],
            "tumor_f1": rf3["tumor_f1"],
            "tumor_auc": rf3["tumor_auc"],
        },
        {
            "dataset": "BRISC 2025 (4-Class)",
            "eval_task": "multiclass_4class",
            "model": f"PCA ({svm3['best_pca_components']}) + SVM (RBF, C={svm3['best_params']['C']})",
            "short_name": "PCA + SVM (RBF)",
            "family": "Classical ML",
            "trainable_params": f"RBF SVs (d={svm3['best_pca_components']})",
            "n_test": svm3["n"],
            "accuracy": svm3["accuracy"],
            "macro_precision": svm3["macro_precision"],
            "macro_recall": svm3["macro_recall"],
            "macro_f1": svm3["macro_f1"],
            "macro_auc": svm3["macro_auc"],
            "tumor_precision": svm3["tumor_precision"],
            "tumor_recall": svm3["tumor_recall"],
            "tumor_f1": svm3["tumor_f1"],
            "tumor_auc": svm3["tumor_auc"],
        },
    ]
    if "ds3_vit_linear_probe" in refs:
        r = refs["ds3_vit_linear_probe"]
        ds3_table.append(
            {
                "dataset": "BRISC 2025 (4-Class)",
                "eval_task": "multiclass_4class",
                "model": "ViT Linear Probing (Tuần 2)",
                "short_name": "ViT Linear Probe",
                "family": "ViT Baseline",
                **r,
            }
        )
    if "ds3_vit_full_ft" in refs:
        r = refs["ds3_vit_full_ft"]
        ds3_table.append(
            {
                "dataset": "BRISC 2025 (4-Class)",
                "eval_task": "multiclass_4class",
                "model": "ViT Full Fine-tuning (Tuần 2)",
                "short_name": "ViT Full Fine-tune",
                "family": "ViT Baseline",
                **r,
            }
        )
    if "ds3_vit_lora" in refs:
        r = refs["ds3_vit_lora"]
        ds3_table.append(
            {
                "dataset": "BRISC 2025 (4-Class)",
                "eval_task": "multiclass_4class",
                "model": "ViT-LoRA (r=8, α=16 — Tuần 3)",
                "short_name": "ViT-LoRA (r=8)",
                "family": "PEFT Proposed",
                **r,
            }
        )

    rf1, svm1 = ds1_ml_res["pca_rf"], ds1_ml_res["pca_svm"]
    ds1_table: List[Dict[str, Any]] = [
        {
            "dataset": "DS1 Navoneel (5-Fold CV)",
            "eval_task": "binary_5fold_cv",
            "model": "PCA + Random Forest (5-Fold CV)",
            "short_name": "PCA + Random Forest",
            "family": "Classical ML",
            "trainable_params": "Ensemble Trees",
            "n_oof": rf1["n_oof"],
            "accuracy": rf1["pooled_accuracy"],
            "macro_precision": rf1["pooled_macro_precision"],
            "macro_recall": rf1["pooled_macro_recall"],
            "macro_f1": rf1["pooled_macro_f1"],
            "tumor_precision": rf1["pooled_precision"],
            "tumor_recall": rf1["pooled_recall"],
            "tumor_f1": rf1["pooled_f1"],
            "tumor_auc": rf1["pooled_auc"],
        },
        {
            "dataset": "DS1 Navoneel (5-Fold CV)",
            "eval_task": "binary_5fold_cv",
            "model": "PCA + SVM (RBF, 5-Fold CV)",
            "short_name": "PCA + SVM (RBF)",
            "family": "Classical ML",
            "trainable_params": "RBF Support Vectors",
            "n_oof": svm1["n_oof"],
            "accuracy": svm1["pooled_accuracy"],
            "macro_precision": svm1["pooled_macro_precision"],
            "macro_recall": svm1["pooled_macro_recall"],
            "macro_f1": svm1["pooled_macro_f1"],
            "tumor_precision": svm1["pooled_precision"],
            "tumor_recall": svm1["pooled_recall"],
            "tumor_f1": svm1["pooled_f1"],
            "tumor_auc": svm1["pooled_auc"],
        },
    ]
    if "ds1_vit_linear_probe" in refs:
        ds1_table.append(
            {
                "dataset": "DS1 Navoneel (5-Fold CV)",
                "eval_task": "binary_5fold_cv",
                "model": "ViT Linear Probing (Tuần 2)",
                "short_name": "ViT Linear Probe",
                "family": "ViT Baseline",
                **refs["ds1_vit_linear_probe"],
            }
        )
    if "ds1_vit_full_ft" in refs:
        ds1_table.append(
            {
                "dataset": "DS1 Navoneel (5-Fold CV)",
                "eval_task": "binary_5fold_cv",
                "model": "ViT Full Fine-tuning (Tuần 2)",
                "short_name": "ViT Full Fine-tune",
                "family": "ViT Baseline",
                **refs["ds1_vit_full_ft"],
            }
        )
    if "ds1_vit_lora" in refs:
        ds1_table.append(
            {
                "dataset": "DS1 Navoneel (5-Fold CV)",
                "eval_task": "binary_5fold_cv",
                "model": "ViT-LoRA (r=8 + Threshold Moving — Tuần 3)",
                "short_name": "ViT-LoRA (r=8)",
                "family": "PEFT Proposed",
                **refs["ds1_vit_lora"],
            }
        )

    fig_ml_path = repo_root / args.fig_ml
    plot_ml_vs_vit_comparison(ds3_table, ds1_table, fig_ml_path)

    # Lưu CSV & JSON đối sánh (tách bạch rõ cột Macro đa lớp và cột Nhị phân lớp Có u)
    with (out_dir / "ml_vs_vit_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        fieldnames = [
            "dataset", "eval_task", "model", "family", "trainable_params", "n_eval",
            "accuracy",
            "macro_precision", "macro_recall", "macro_f1", "macro_auc_ovr",
            "tumor_precision", "tumor_recall_sensitivity", "tumor_f1", "tumor_binary_auc",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in ds3_table:
            writer.writerow(
                {
                    "dataset": r["dataset"],
                    "eval_task": r["eval_task"],
                    "model": r["model"],
                    "family": r["family"],
                    "trainable_params": r["trainable_params"],
                    "n_eval": r["n_test"],
                    "accuracy": f"{r['accuracy']:.4f}",
                    "macro_precision": f"{r['macro_precision']:.4f}",
                    "macro_recall": f"{r['macro_recall']:.4f}",
                    "macro_f1": f"{r['macro_f1']:.4f}",
                    "macro_auc_ovr": "" if r["macro_auc"] is None else f"{r['macro_auc']:.4f}",
                    "tumor_precision": f"{r['tumor_precision']:.4f}",
                    "tumor_recall_sensitivity": f"{r['tumor_recall']:.4f}",
                    "tumor_f1": f"{r['tumor_f1']:.4f}",
                    "tumor_binary_auc": "" if r["tumor_auc"] is None else f"{r['tumor_auc']:.4f}",
                }
            )
        for r in ds1_table:
            writer.writerow(
                {
                    "dataset": r["dataset"],
                    "eval_task": r["eval_task"],
                    "model": r["model"],
                    "family": r["family"],
                    "trainable_params": r["trainable_params"],
                    "n_eval": r["n_oof"],
                    "accuracy": f"{r['accuracy']:.4f}",
                    "macro_precision": f"{r['macro_precision']:.4f}",
                    "macro_recall": f"{r['macro_recall']:.4f}",
                    "macro_f1": f"{r['macro_f1']:.4f}",
                    "macro_auc_ovr": "",
                    "tumor_precision": f"{r['tumor_precision']:.4f}",
                    "tumor_recall_sensitivity": f"{r['tumor_recall']:.4f}",
                    "tumor_f1": f"{r['tumor_f1']:.4f}",
                    "tumor_binary_auc": "" if r["tumor_auc"] is None else f"{r['tumor_auc']:.4f}",
                }
            )

    full_comparison = {
        "feature_mode": args.feature_mode,
        "elapsed_sec": float(time.perf_counter() - t_start),
        "ds3_brisc2025_ml_details": ds3_ml_res,
        "ds1_navoneel_5fold_ml_details": ds1_ml_res,
        "ds3_comparison_table": ds3_table,
        "ds1_comparison_table": ds1_table,
    }
    (out_dir / "ml_vs_vit_comparison.json").write_text(
        json.dumps(full_comparison, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    write_markdown_report(
        out_md=out_dir / "BAO_CAO_PCA_TSNE_KMEANS_SVM_RF.md",
        ds3_unsup=ds3_unsup_res,
        cross_unsup=cross_unsup_res,
        ds3_ml=ds3_ml_res,
        ds1_ml=ds1_ml_res,
        ds3_table=ds3_table,
        ds1_table=ds1_table,
        feature_mode=args.feature_mode,
    )

    print(f"Hoàn tất sau {full_comparison['elapsed_sec']:.1f}s!")
    print(f"  - Biểu đồ không giám sát: {args.fig_unsup}")
    print(f"  - Biểu đồ đối sánh ML vs ViT: {args.fig_ml}")
    print(f"  - Báo cáo & CSV/JSON: {args.out_dir}")
    return full_comparison


if __name__ == "__main__":
    main()
