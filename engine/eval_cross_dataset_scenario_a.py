"""Điều phối Kiểm thử Chéo Kịch bản A (Tuần 6 — Kế hoạch rút gọn): Train (DS2 + DS3) → Zero-shot Test DS1.

Quy ước chống rò rỉ dữ liệu nghiêm ngặt:
- Hỗ trợ tự động nạp danh sách loại trừ `scenario_a_dedup_audit.json` (ảnh trùng pixel SHA-256 / dHash giữa
  DS2+DS3 và DS1) trước khi huấn luyện `ViT-LoRA` trên tập gộp `DS2 (indk214) + DS3 (BRISC 2025)`.
- Tập đích `DS1 (Navoneel, 253 ảnh)` chỉ được sử dụng duy nhất ở pha đánh giá Zero-shot cuối cùng
  (không tham gia huấn luyện hay chọn checkpoint/ngưỡng).
- Xuất đầy đủ: `Confusion Matrix`, đường cong `ROC-AUC`, đường cong `Precision-Recall (PR-AUC / AP)`,
  `scenario_a_predictions.csv` và `scenario_a_summary.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from data.unified_dataset import DEFAULT_ANNOTATION_FILES, UnifiedBrainMRIDataset
from models.vit_lora import ViTLoRA
from utils.losses import BoxRegressionLoss, FocalLossWithLabelSmoothing


def filter_leak_free_records(
    records: Sequence[Dict[str, Any]],
    exclude_paths: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Loại bỏ mọi bản ghi có `img_path` nằm trong danh sách trùng lặp liên miền với DS1."""
    if not exclude_paths:
        return list(records), 0
    excl = {str(Path(p).as_posix()) for p in exclude_paths}
    kept: List[Dict[str, Any]] = []
    removed = 0
    for r in records:
        norm_p = str(Path(str(r.get("img_path", ""))).as_posix())
        if norm_p in excl:
            removed += 1
        else:
            kept.append(r)
    return kept, removed


def evaluate_binary_zero_shot_probs(
    y_true: np.ndarray,
    tumor_probs: np.ndarray,
    thresholds: Sequence[float] = (0.35, 0.40, 0.50),
) -> Dict[str, Any]:
    """Tính toàn bộ bộ chỉ số sàng lọc nhị phân (Confusion Matrix, ROC-AUC, PR-AUC) tại nhiều ngưỡng τ."""
    yt = np.asarray(y_true, dtype=int)
    yp_prob = np.asarray(tumor_probs, dtype=np.float64)

    roc_auc = float(roc_auc_score(yt, yp_prob)) if len(np.unique(yt)) > 1 else float("nan")
    pr_auc = float(average_precision_score(yt, yp_prob)) if len(np.unique(yt)) > 1 else float("nan")
    fpr, tpr, _ = roc_curve(yt, yp_prob) if len(np.unique(yt)) > 1 else (np.array([0, 1]), np.array([0, 1]), np.array([1, 0]))
    prec_c, rec_c, _ = precision_recall_curve(yt, yp_prob) if len(np.unique(yt)) > 1 else (np.array([1, 1]), np.array([0, 1]), np.array([0.5]))

    by_tau: Dict[str, Dict[str, Any]] = {}
    for tau in thresholds:
        pred = (yp_prob >= float(tau)).astype(int)
        cm = confusion_matrix(yt, pred, labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        by_tau[f"{tau:.2f}"] = {
            "threshold": float(tau),
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "accuracy": float((tp + tn) / max(len(yt), 1)),
            "tumor_precision": float(precision_score(yt, pred, zero_division=0)),
            "tumor_recall_sensitivity": float(recall_score(yt, pred, zero_division=0)),
            "specificity": float(tn / max(tn + fp, 1)),
            "tumor_f1": float(f1_score(yt, pred, zero_division=0)),
            "macro_recall": float(0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))),
            "confusion_matrix": cm.tolist(),
        }

    return {
        "n_samples": int(len(yt)),
        "n_tumor_gt": int(np.sum(yt == 1)),
        "n_no_tumor_gt": int(np.sum(yt == 0)),
        "binary_roc_auc": roc_auc,
        "pr_auc_ap": pr_auc,
        "thresholds": by_tau,
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_curve": {"precision": prec_c.tolist(), "recall": rec_c.tolist()},
    }


def plot_scenario_a_diagnostics(
    eval_res: Dict[str, Any],
    primary_tau: float,
    out_png: Path,
    title_prefix: str = "Kịch bản Chéo A: Train (DS2 + DS3) → Zero-shot Test DS1 Navoneel (n = 253)",
) -> None:
    """Xuất hình 3-panel chuẩn học thuật: Confusion Matrix, ROC Curve và Precision-Recall Curve."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tau_key = f"{primary_tau:.2f}"
    tau_block = eval_res["thresholds"].get(tau_key) or next(iter(eval_res["thresholds"].values()))
    cm = np.array(tau_block["confusion_matrix"], dtype=int)

    plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 11.5})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=220)
    fig.suptitle(title_prefix, fontsize=13.5, fontweight="bold", y=0.99)

    # Panel (a): Confusion Matrix
    ax0 = axes[0]
    im = ax0.imshow(cm, cmap="Blues")
    ax0.set_xticks([0, 1])
    ax0.set_yticks([0, 1])
    ax0.set_xticklabels(["No Tumor (Pred)", "Tumor (Pred)"], fontweight="bold")
    ax0.set_yticklabels(["No Tumor (GT)", "Tumor (GT)"], fontweight="bold")
    thresh_col = cm.max() * 0.55
    for r in range(2):
        for c in range(2):
            val = cm[r, c]
            pct = 100.0 * val / max(cm[r].sum(), 1)
            ax0.text(
                c, r, f"{val}\n({pct:.1f}%)",
                ha="center", va="center",
                color="white" if val > thresh_col else "#111827",
                fontsize=11, fontweight="bold",
            )
    ax0.set_title(
        f"(a) Confusion Matrix (τ = {tau_block['threshold']:.2f})\n"
        f"Recall={tau_block['tumor_recall_sensitivity']*100:.2f}% | Spec={tau_block['specificity']*100:.2f}%",
        fontweight="bold",
    )
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)

    # Panel (b): ROC Curve
    ax1 = axes[1]
    fpr = eval_res["roc_curve"]["fpr"]
    tpr = eval_res["roc_curve"]["tpr"]
    ax1.plot(fpr, tpr, color="#0969da", lw=2.4, label=f"ViT-LoRA Zero-shot (AUC = {eval_res['binary_roc_auc']:.4f})")
    ax1.plot([0, 1], [0, 1], color="#6e7781", ls="--", lw=1.2, label="Random Classifier")
    op_fpr = 1.0 - tau_block["specificity"]
    op_tpr = tau_block["tumor_recall_sensitivity"]
    ax1.scatter([op_fpr], [op_tpr], color="#cf222e", s=70, zorder=6, label=f"τ={tau_block['threshold']:.2f} (TPR={op_tpr*100:.1f}%)")
    ax1.set_xlabel("False Positive Rate (1 − Specificity)")
    ax1.set_ylabel("True Positive Rate (Tumor Recall / Sensitivity)")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.05)
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.8, frameon=True)
    ax1.set_title("(b) Đường cong ROC (Binary ROC-AUC)", fontweight="bold")

    # Panel (c): Precision-Recall Curve
    ax2 = axes[2]
    pr_r = eval_res["pr_curve"]["recall"]
    pr_p = eval_res["pr_curve"]["precision"]
    ax2.plot(pr_r, pr_p, color="#1a7f37", lw=2.4, label=f"ViT-LoRA Zero-shot (AP = {eval_res['pr_auc_ap']:.4f})")
    baseline_prev = eval_res["n_tumor_gt"] / max(eval_res["n_samples"], 1)
    ax2.axhline(baseline_prev, color="#6e7781", ls="--", lw=1.2, label=f"Tỷ lệ lớp Có u ({baseline_prev*100:.1f}%)")
    ax2.scatter(
        [tau_block["tumor_recall_sensitivity"]],
        [tau_block["tumor_precision"]],
        color="#cf222e", s=70, zorder=6,
        label=f"τ={tau_block['threshold']:.2f} (F1={tau_block['tumor_f1']*100:.1f}%)",
    )
    ax2.set_xlabel("Tumor Recall (Sensitivity)")
    ax2.set_ylabel("Tumor Precision")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(0.45, 1.05)
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=8.8, frameon=True)
    ax2.set_title("(c) Đường cong Precision–Recall (PR-AUC)", fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def load_vit_lora_checkpoint(
    ckpt_path: Path,
    device: str,
    default_num_classes: int = 4,
    default_r: int = 8,
    default_alpha: int = 16,
) -> ViTLoRA:
    """Nạp checkpoint ViT-LoRA tương thích cả transformers 4.x/5.x và định dạng checkpoint Tuần 3."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        sd = raw.get("model_state_dict") or raw.get("state_dict") or raw
        cfg_meta = raw.get("config") or {}
    else:
        sd, cfg_meta = raw, {}

    num_classes = int(cfg_meta.get("num_classes") or (2 if cfg_meta.get("task") == "binary" else default_num_classes))
    lora_r = int(cfg_meta.get("lora_r", default_r))
    lora_alpha = int(cfg_meta.get("lora_alpha", default_alpha))
    use_box_head = any(k.startswith("box_head.") for k in sd.keys())

    model = ViTLoRA(
        num_classes=num_classes,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        use_box_head=use_box_head,
        pretrained=True,
    )
    model_keys = set(model.state_dict().keys())
    if not any(k in model_keys for k in sd if "lora_" in k):
        remapped = {}
        for k, v in sd.items():
            nk = k.replace(".attention.query.", ".attention.q_proj.").replace(".attention.value.", ".attention.v_proj.")
            if nk not in model_keys:
                nk = k.replace(".attention.q_proj.", ".attention.query.").replace(".attention.v_proj.", ".attention.value.")
            remapped[nk] = v
        sd = remapped
    model.load_state_dict(sd, strict=False)
    return model.to(device).eval()


def train_combined_ds2_ds3(
    ann_files: Sequence[str],
    exclude_paths: Sequence[str],
    out_dir: Path,
    device: str,
    epochs: int = 15,
    batch_size: int = 32,
    lr_lora: float = 3e-4,
    lr_head: float = 1e-3,
    lora_r: int = 8,
    lora_alpha: int = 16,
    use_amp: bool = True,
    seed: int = 42,
) -> Path:
    """Huấn luyện ViT-LoRA trên tập hợp DS2 (indk214) + DS3 (BRISC 2025) không rò rỉ với DS1."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_ds = UnifiedBrainMRIDataset(list(ann_files), train=True, datasets=["indk214", "brisc2025"], split="train")
    val_ds = UnifiedBrainMRIDataset(list(ann_files), train=False, datasets=["indk214", "brisc2025"], split="val")

    train_ds.records, n_rem_tr = filter_leak_free_records(train_ds.records, exclude_paths)
    val_ds.records, n_rem_va = filter_leak_free_records(val_ds.records, exclude_paths)
    print(f"[Scenario A Train] DS2+DS3 train={len(train_ds)} (excluded={n_rem_tr}), val={len(val_ds)} (excluded={n_rem_va})")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=(device != "cpu"))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=(device != "cpu"))

    model = ViTLoRA(num_classes=4, lora_r=lora_r, lora_alpha=lora_alpha, use_box_head=True, pretrained=True).to(device)
    cls_loss_fn = FocalLossWithLabelSmoothing(label_smoothing=0.05)
    box_loss_fn = BoxRegressionLoss()

    lora_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in name:
            lora_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW(
        [{"params": lora_params, "lr": lr_lora}, {"params": head_params, "lr": lr_head}],
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.startswith("cuda")))

    best_val_loss = float("inf")
    best_ckpt = out_dir / "best_vit_lora_ds2_ds3.pt"
    out_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n_tr = 0
        for batch in train_loader:
            x = batch["image_224"].to(device, non_blocking=True)
            y = batch["sub_class_label"].long().to(device, non_blocking=True)
            gt_box = batch["gt_box"].float().to(device, non_blocking=True) / 1024.0
            has_box = (batch["has_mask"].bool() & (batch["has_tumor"] == 1)).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(use_amp and device.startswith("cuda"))):
                out = model(x, return_dict=True)
                l_cls = cls_loss_fn(out["logits"], y)
                l_box = box_loss_fn(out["pred_boxes"], gt_box, mask=has_box) if has_box.any() else torch.tensor(0.0, device=device)
                loss = l_cls + l_box
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item()) * len(y)
            n_tr += len(y)
        scheduler.step()

        model.eval()
        va_loss = 0.0
        n_va = 0
        with torch.no_grad():
            for batch in val_loader:
                x = batch["image_224"].to(device, non_blocking=True)
                y = batch["sub_class_label"].long().to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(use_amp and device.startswith("cuda"))):
                    out = model(x, return_dict=True)
                    loss = cls_loss_fn(out["logits"], y)
                va_loss += float(loss.item()) * len(y)
                n_va += len(y)
        va_loss /= max(n_va, 1)
        print(f"  Epoch {ep:02d}/{epochs} | train_loss={tr_loss/max(n_tr,1):.4f} | val_cls_loss={va_loss:.4f}", flush=True)
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": ep,
                    "best_val_loss": best_val_loss,
                    "config": {
                        "num_classes": 4,
                        "lora_r": lora_r,
                        "lora_alpha": lora_alpha,
                        "train_datasets": ["indk214", "brisc2025"],
                        "excluded_overlap_count": n_rem_tr + n_rem_va,
                    },
                },
                best_ckpt,
            )
    return best_ckpt


@torch.no_grad()
def evaluate_zero_shot_on_ds1(
    model: torch.nn.Module,
    ann_files: Sequence[str],
    device: str,
    batch_size: int = 32,
    use_amp: bool = True,
    thresholds: Sequence[float] = (0.35, 0.40, 0.50),
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Đánh giá Zero-shot Cross-Dataset trên toàn bộ 253 ảnh của DS1 (Navoneel)."""
    ds1 = UnifiedBrainMRIDataset(list(ann_files), train=False, datasets=["navoneel"], split=None)
    loader = DataLoader(ds1, batch_size=batch_size, shuffle=False, num_workers=0)

    y_true_list: List[int] = []
    prob_list: List[float] = []
    pred_rows: List[Dict[str, Any]] = []
    idx_cursor = 0

    model.eval()
    for batch in loader:
        x = batch["image_224"].to(device)
        yt = batch["has_tumor"].numpy().astype(int)
        with torch.amp.autocast("cuda", enabled=(use_amp and device.startswith("cuda"))):
            out = model(x, return_dict=True) if hasattr(model, "forward") else model(x)
        logits = out["logits"] if isinstance(out, dict) else out
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        p_tumor = probs[:, 1] if probs.shape[1] == 2 else (1.0 - probs[:, 0])

        for i in range(len(yt)):
            rec = ds1.records[idx_cursor]
            y_true_list.append(int(yt[i]))
            prob_list.append(float(p_tumor[i]))
            pred_rows.append(
                {
                    "sample_idx": idx_cursor,
                    "img_path": rec["img_path"],
                    "gt_has_tumor": int(yt[i]),
                    "p_tumor": round(float(p_tumor[i]), 6),
                    "pred_tau_035": int(p_tumor[i] >= 0.35),
                    "pred_tau_040": int(p_tumor[i] >= 0.40),
                    "pred_tau_050": int(p_tumor[i] >= 0.50),
                }
            )
            idx_cursor += 1

    metrics = evaluate_binary_zero_shot_probs(np.array(y_true_list), np.array(prob_list), thresholds=thresholds)
    return metrics, pred_rows


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Kiểm thử Chéo Kịch bản A: Train (DS2+DS3) → Zero-shot Test DS1 (253 ảnh).")
    p.add_argument("--vit-ckpt", type=str, default=None, help="Đường dẫn checkpoint ViT-LoRA có sẵn để chạy Zero-shot trên DS1.")
    p.add_argument("--train-combined", action="store_true", help="Huấn luyện ViT-LoRA mới trên tập gộp DS2 + DS3 trước khi đánh giá DS1.")
    p.add_argument("--dedup-audit", type=str, default="reports/tuan6/scenario_a_dedup_audit.json", help="Tệp danh sách loại trừ ảnh trùng với DS1.")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--primary-tau", type=float, default=0.35)
    p.add_argument("--out-dir", type=str, default="reports/tuan6/scenario_a")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    exclude_paths: List[str] = []
    dedup_p = Path(args.dedup_audit)
    if dedup_p.exists():
        dedup = json.loads(dedup_p.read_text(encoding="utf-8-sig"))
        exclude_paths = list(dedup.get("recommended_exclude_from_scenario_a_train") or [])

    if args.train_combined:
        ckpt_path = train_combined_ds2_ds3(
            ann_files=DEFAULT_ANNOTATION_FILES,
            exclude_paths=exclude_paths,
            out_dir=out_dir,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            use_amp=args.amp,
            seed=args.seed,
        )
    elif args.vit_ckpt:
        ckpt_path = Path(args.vit_ckpt)
    else:
        raise ValueError("Cần truyền `--vit-ckpt <path>` hoặc bật `--train-combined`.")

    model = load_vit_lora_checkpoint(ckpt_path, device=device)
    metrics, pred_rows = evaluate_zero_shot_on_ds1(
        model, DEFAULT_ANNOTATION_FILES, device=device, batch_size=args.batch_size, use_amp=args.amp
    )

    with (out_dir / "scenario_a_predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pred_rows[0].keys()))
        w.writeheader()
        w.writerows(pred_rows)

    summary_save = {k: v for k, v in metrics.items() if k not in ("roc_curve", "pr_curve")}
    summary_save["checkpoint_used"] = str(ckpt_path.name)
    summary_save["excluded_overlap_from_train"] = len(exclude_paths)
    (out_dir / "scenario_a_summary.json").write_text(
        json.dumps(summary_save, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_scenario_a_diagnostics(metrics, primary_tau=args.primary_tau, out_png=out_dir / "fig_scenario_a_cm_roc_pr.png")
    t_prim = metrics["thresholds"][f"{args.primary_tau:.2f}"]
    print(
        f"[Scenario A Zero-shot DS1 (n={metrics['n_samples']})] "
        f"ROC-AUC={metrics['binary_roc_auc']:.4f} | PR-AUC={metrics['pr_auc_ap']:.4f} | "
        f"τ={args.primary_tau:.2f}: Acc={t_prim['accuracy']*100:.2f}%, "
        f"Tumor Recall={t_prim['tumor_recall_sensitivity']*100:.2f}%, Spec={t_prim['specificity']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
