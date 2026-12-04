"""Unit tests cho pipeline học không giám sát (PCA, t-SNE, K-Means) & ML cổ điển (PCA + SVM / RF)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.unsupervised_and_ml_baselines import (
    compute_cluster_purity,
    extract_mri_radiomic_features,
    plot_ml_vs_vit_comparison,
    plot_unsupervised_figure,
    run_ds1_5fold_cv_pca_ml,
    run_unsupervised_core,
    train_and_eval_pca_ml_multiclass,
)


class TestUnsupervisedAndMLBaselines(unittest.TestCase):
    def test_extract_mri_radiomic_features_shape_and_asymmetry(self) -> None:
        sym_img = np.zeros((128, 128, 3), dtype=np.uint8)
        sym_img[24:104, 24:104] = 90

        tumor_img = sym_img.copy()
        tumor_img[40:76, 78:100] = 235  # Khối tăng tín hiệu lệch bán cầu phải

        f_sym = extract_mri_radiomic_features(sym_img)
        f_tum = extract_mri_radiomic_features(tumor_img)
        f_gray = extract_mri_radiomic_features(sym_img[:, :, 0])

        self.assertEqual(f_sym.shape, (682,))
        self.assertEqual(f_tum.shape, (682,))
        self.assertEqual(f_gray.shape, (682,))
        self.assertEqual(f_sym.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(f_tum)))

        # Bất đối xứng bán cầu (vị trí index 608) trên ảnh có u một bên phải cao hơn ảnh đối xứng
        self.assertGreater(float(f_tum[608]), float(f_sym[608]))

    def test_unsupervised_core_pca_tsne_kmeans(self) -> None:
        rng = np.random.default_rng(123)
        centers = rng.normal(0.0, 5.0, size=(4, 40))
        X_list, y_list = [], []
        for c in range(4):
            X_list.append(centers[c] + rng.normal(0.0, 0.8, size=(20, 40)))
            y_list.append(np.full(20, c, dtype=int))
        X = np.vstack(X_list).astype(np.float32)
        y = np.concatenate(y_list)

        res = run_unsupervised_core(X, y, k_values=(2, 4), primary_k=4, tsne_perplexity=10.0, seed=42)
        self.assertEqual(res["n_samples"], 80)
        self.assertEqual(res["pca_2d"].shape, (80, 2))
        self.assertEqual(res["tsne_2d"].shape, (80, 2))
        self.assertEqual(res["primary_clusters"].shape, (80,))

        cum_var = np.array(res["cumulative_variance_ratio"])
        self.assertTrue(np.all(np.diff(cum_var) >= -1e-7))

        k4 = next(r for r in res["kmeans_sweep"] if r["k"] == 4)
        self.assertGreater(k4["purity"], 0.85)
        self.assertGreater(k4["nmi"], 0.70)
        self.assertAlmostEqual(compute_cluster_purity(y, y), 1.0)

    def test_pca_svm_and_rf_multiclass_and_5fold_cv(self) -> None:
        rng = np.random.default_rng(7)
        centers = rng.normal(0.0, 4.0, size=(4, 48))
        X_parts, y_parts = [], []
        for c in range(4):
            X_parts.append(centers[c] + rng.normal(0.0, 0.9, size=(45, 48)))
            y_parts.append(np.full(45, c, dtype=int))
        X = np.vstack(X_parts).astype(np.float32)
        y = np.concatenate(y_parts)
        perm = rng.permutation(len(y))
        X, y = X[perm], y[perm]

        ml_res = train_and_eval_pca_ml_multiclass(
            X[:100], y[:100],
            X[100:140], y[100:140],
            X[140:], y[140:],
            pca_dims=(8, 16),
            seed=42,
        )
        self.assertGreater(ml_res["pca_svm"]["accuracy"], 0.85)
        self.assertGreater(ml_res["pca_rf"]["accuracy"], 0.80)
        self.assertGreater(ml_res["pca_svm"]["tumor_recall"], 0.85)

        # Kiểm thử 5-Fold CV nhị phân
        y_bin = (y[:100] > 0).astype(int)
        folds = np.arange(100) % 5
        cv_res = run_ds1_5fold_cv_pca_ml(X[:100], y_bin, folds, pca_dims=(8, 12), seed=42)
        self.assertEqual(cv_res["pca_svm"]["n_oof"], 100)
        self.assertGreater(cv_res["pca_svm"]["pooled_auc"], 0.85)
        self.assertGreater(cv_res["pca_rf"]["pooled_f1"], 0.80)

    def test_plot_generators_create_non_empty_pngs(self) -> None:
        rng = np.random.default_rng(99)
        X = rng.normal(0.0, 1.5, size=(48, 24)).astype(np.float32)
        y = np.repeat([0, 1, 2, 3], 12)
        unsup = run_unsupervised_core(X, y, k_values=(2, 3, 4), primary_k=4, tsne_perplexity=8.0, seed=42)

        with tempfile.TemporaryDirectory() as tmp:
            p_unsup = Path(tmp) / "unsup.png"
            p_ml = Path(tmp) / "ml_vs_vit.png"

            plot_unsupervised_figure(
                ds3_unsup=unsup,
                ds3_labels=y,
                cross_unsup=unsup,
                cross_ds_labels=y,
                cross_ds_names=["navoneel", "indk214", "brisc2025", "brats2020"],
                out_png=p_unsup,
            )
            ds3_rows = [
                {"short_name": "PCA + RF", "accuracy": 0.80, "macro_f1": 0.79, "macro_recall": 0.80, "tumor_recall": 0.91},
                {"short_name": "PCA + SVM", "accuracy": 0.86, "macro_f1": 0.85, "macro_recall": 0.86, "tumor_recall": 0.94},
                {"short_name": "ViT-LoRA", "accuracy": 0.98, "macro_f1": 0.98, "macro_recall": 0.98, "tumor_recall": 0.996},
            ]
            ds1_rows = [
                {"short_name": "PCA + RF", "accuracy": 0.79, "tumor_f1": 0.83, "tumor_recall": 0.87, "tumor_auc": 0.86},
                {"short_name": "PCA + SVM", "accuracy": 0.82, "tumor_f1": 0.85, "tumor_recall": 0.89, "tumor_auc": 0.89},
                {"short_name": "ViT-LoRA", "accuracy": 0.90, "tumor_f1": 0.92, "tumor_recall": 0.955, "tumor_auc": 0.959},
            ]
            plot_ml_vs_vit_comparison(ds3_rows, ds1_rows, p_ml)

            self.assertTrue(p_unsup.exists() and p_unsup.stat().st_size > 10_000)
            self.assertTrue(p_ml.exists() and p_ml.stat().st_size > 10_000)


if __name__ == "__main__":
    unittest.main()
