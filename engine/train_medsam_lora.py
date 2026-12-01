"""Huấn luyện và đánh giá MedSAM-LoRA trên BraTS2020 (Tuần 4) + Đối sánh Dice & HD95 với MedSAM Zero-shot (Tuần 2).

Ví dụ sử dụng:
    # 1. Huấn luyện đầy đủ MedSAM-LoRA trên BraTS2020 và tự động đối sánh với MedSAM Zero-shot trên tập test
    python -m engine.train_medsam_lora --ann dataset/brats2020_annotations.json --epochs 10 --batch-size 2 --grad-accum 8 --amp --out runs/medsam_lora_brats

    # 2. Chạy kiểm thử nhanh 50 mẫu trên GPU 8GB
    python -m engine.train_medsam_lora --ann dataset/brats2020_annotations_local.json --epochs 2 --limit 50 --batch-size 1 --grad-accum 4 --amp --out runs/smoke_medsam_lora

    # 3. Chỉ chạy đánh giá & đối sánh Dice / HD95 giữa MedSAM Zero-shot (Tuần 2) và MedSAM-LoRA (Tuần 4)
    python -m engine.train_medsam_lora --ann dataset/brats2020_annotations.json --eval-only --resume-weights runs/medsam_lora_brats/best_medsam_lora.pt --eval-split test --out runs/medsam_lora_brats
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from data.unified_dataset import UnifiedBrainMRIDataset  # noqa: E402
from models.medsam_lora import MedSAMLoRA, _load_sam_vit_b  # noqa: E402
from utils.losses import BinaryDiceBCELoss  # noqa: E402
from utils.metrics import SegmentationMeter, dice_score, hd95, iou_score  # noqa: E402


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def jitter_boxes_1024(boxes: torch.Tensor, jitter_ratio: float = 0.08) -> torch.Tensor:
    """Thêm nhiễu nhẹ ±jitter_ratio vào hộp chuẩn [x0, y0, x1, y1] hệ 1024 khi train để tăng độ bền."""
    if jitter_ratio <= 0.0:
        return boxes
    b = boxes.clone()
    w = (b[:, 2] - b[:, 0]).clamp(min=2.0)
    h = (b[:, 3] - b[:, 1]).clamp(min=2.0)
    noise = (torch.rand_like(b) * 2.0 - 1.0) * jitter_ratio
    dx0, dy0, dx1, dy1 = noise[:, 0] * w, noise[:, 1] * h, noise[:, 2] * w, noise[:, 3] * h
    b[:, 0] = (b[:, 0] + dx0).clamp(0.0, 1022.0)
    b[:, 1] = (b[:, 1] + dy0).clamp(0.0, 1022.0)
    b[:, 2] = torch.maximum(b[:, 0] + 2.0, (b[:, 2] + dx1).clamp(2.0, 1024.0))
    b[:, 3] = torch.maximum(b[:, 1] + 2.0, (b[:, 3] + dy1).clamp(2.0, 1024.0))
    return b


def build_tumor_dataset(
    ann_files: list[str],
    datasets: list[str],
    split: str,
    train: bool,
    limit: int = 0,
    seed: int = 42,
    root: str | None = None,
) -> UnifiedBrainMRIDataset:
    ds_filter = None if (datasets and "all" in [d.lower() for d in datasets]) else datasets
    ds = UnifiedBrainMRIDataset(ann_files, train=train, datasets=ds_filter, split=split, root=root)
    ds.records = [
        r for r in ds.records
        if r.get("has_mask") and r.get("mask_path") and int(r.get("has_tumor", 0)) == 1
    ]
    if limit and len(ds.records) > limit:
        rng = np.random.RandomState(seed)
        keep = sorted(rng.choice(len(ds.records), limit, replace=False))
        ds.records = [ds.records[i] for i in keep]
    if not ds.records:
        raise SystemExit(f"Không có mẫu có u + mask cho datasets={datasets}, split={split}.")
    return ds


def train_one_epoch(
    model: MedSAMLoRA,
    loader: DataLoader,
    criterion: BinaryDiceBCELoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: str,
    amp: bool,
    grad_accum: int,
    box_jitter: float,
    grad_clip: float,
    log_every: int = 50,
) -> dict:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    loss_sum, dice_loss_sum, bce_loss_sum, n = 0.0, 0.0, 0.0, 0
    dice_vals = []
    t0 = time.time()

    for step, batch in enumerate(loader, start=1):
        img = batch["image_1024"].to(device, non_blocking=True)
        gt_mask = batch["gt_mask"].to(device, non_blocking=True)
        boxes = batch["gt_box"].to(device, non_blocking=True)
        has_box = batch["has_box"].to(device, non_blocking=True)

        if not bool(has_box.all()):
            valid = has_box.bool()
            if not bool(valid.any()):
                continue
            img, gt_mask, boxes = img[valid], gt_mask[valid], boxes[valid]

        if box_jitter > 0.0:
            boxes = jitter_boxes_1024(boxes, jitter_ratio=box_jitter)

        with torch.amp.autocast("cuda", enabled=amp and device.startswith("cuda")):
            out = model(img, boxes, normalize=True, out_size=(1024, 1024))
            loss_dict = criterion(out["logits"], gt_mask)
            loss = loss_dict["loss"] / max(grad_accum, 1)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()

        is_step = (step % grad_accum == 0) or (step == len(loader))
        if is_step:
            if scaler is not None and scaler.is_enabled():
                scaler.unscale_(optimizer)
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], grad_clip
                    )
                scaler.step(optimizer)
                scaler.update()
            else:
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], grad_clip
                    )
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        bsz = img.shape[0]
        loss_sum += float(loss_dict["loss"].item()) * bsz
        dice_loss_sum += float(loss_dict["dice_loss"].item()) * bsz
        bce_loss_sum += float(loss_dict["bce_loss"].item()) * bsz
        n += bsz

        with torch.no_grad():
            preds = (torch.sigmoid(out["logits"][:, 0]) > model.threshold).cpu().numpy()
            gts = (gt_mask > 0).cpu().numpy()
            for p, g in zip(preds, gts):
                dice_vals.append(dice_score(p, g))

        if log_every > 0 and (step % log_every == 0 or step == len(loader)):
            print(
                f"  [Train] step {step}/{len(loader)} | loss={loss_sum/max(n,1):.4f} "
                f"| dice={np.mean(dice_vals):.4f} | {time.time()-t0:.1f}s",
                flush=True,
            )

    return {
        "loss": loss_sum / max(n, 1),
        "dice_loss": dice_loss_sum / max(n, 1),
        "bce_loss": bce_loss_sum / max(n, 1),
        "dice": float(np.mean(dice_vals)) if dice_vals else 0.0,
        "n": n,
    }


@torch.no_grad()
def evaluate_segmentation(
    model: MedSAMLoRA,
    loader: DataLoader,
    criterion: BinaryDiceBCELoss | None,
    device: str,
    amp: bool = False,
    compute_hd95: bool = True,
) -> dict:
    model.eval()
    meter = SegmentationMeter(spacing=1.0)
    loss_sum, n = 0.0, 0
    per_sample = []

    for batch in loader:
        img = batch["image_1024"].to(device, non_blocking=True)
        gt_mask = batch["gt_mask"].to(device, non_blocking=True)
        boxes = batch["gt_box"].to(device, non_blocking=True)
        has_box = batch["has_box"].to(device, non_blocking=True)
        if not bool(has_box.all()):
            valid = has_box.bool()
            if not bool(valid.any()):
                continue
            img, gt_mask, boxes = img[valid], gt_mask[valid], boxes[valid]

        with torch.amp.autocast("cuda", enabled=amp and device.startswith("cuda")):
            out = model(img, boxes, normalize=True, out_size=(1024, 1024))
            if criterion is not None:
                loss_sum += float(criterion(out["logits"], gt_mask)["loss"].item()) * img.shape[0]

        preds = (torch.sigmoid(out["logits"][:, 0]) > model.threshold).cpu().numpy()
        gts = (gt_mask > 0).cpu().numpy()
        for p, g in zip(preds, gts):
            if compute_hd95:
                r = meter.update(p, g)
            else:
                r = {
                    "dice": dice_score(p, g),
                    "iou": iou_score(p, g),
                    "hd95": float("nan"),
                    "pred_empty": bool(not p.any()),
                    "gt_empty": bool(not g.any()),
                }
                meter.rows.append(r)
            per_sample.append(r)
        n += img.shape[0]

    summary = meter.summary()
    summary["loss"] = loss_sum / max(n, 1) if criterion is not None else float("nan")
    summary["per_sample"] = per_sample
    return summary


@torch.no_grad()
def evaluate_zeroshot_medsam(
    sam_model: torch.nn.Module,
    loader: DataLoader,
    device: str,
    amp: bool = False,
    threshold: float = 0.5,
) -> dict:
    """Chạy MedSAM Zero-shot (trọng số gốc Tuần 2) trên CÙNG DataLoader để đo Dice & HD95 đối sánh."""
    sam_model.eval()
    meter = SegmentationMeter(spacing=1.0)
    per_sample = []
    dense_pe = sam_model.prompt_encoder.get_dense_pe()

    for batch in loader:
        img = batch["image_1024"].to(device, non_blocking=True)
        gt_mask = batch["gt_mask"].to(device, non_blocking=True)
        boxes = batch["gt_box"].to(device, non_blocking=True)
        has_box = batch["has_box"].to(device, non_blocking=True)
        if not bool(has_box.all()):
            valid = has_box.bool()
            if not bool(valid.any()):
                continue
            img, gt_mask, boxes = img[valid], gt_mask[valid], boxes[valid]

        x = MedSAMLoRA.preprocess_batch(img)
        with torch.amp.autocast("cuda", enabled=amp and device.startswith("cuda")):
            embed = sam_model.image_encoder(x)
            logits_list = []
            for i in range(x.shape[0]):
                sparse_i, dense_i = sam_model.prompt_encoder(
                    points=None, boxes=boxes[i : i + 1, None, :], masks=None
                )
                lg_i, _ = sam_model.mask_decoder(
                    image_embeddings=embed[i : i + 1],
                    image_pe=dense_pe,
                    sparse_prompt_embeddings=sparse_i,
                    dense_prompt_embeddings=dense_i,
                    multimask_output=False,
                )
                logits_list.append(lg_i)
            logits_256 = torch.cat(logits_list, dim=0)
            probs = F.interpolate(torch.sigmoid(logits_256), size=(1024, 1024), mode="bilinear", align_corners=False)

        preds = (probs[:, 0] > threshold).cpu().numpy()
        gts = (gt_mask > 0).cpu().numpy()
        for p, g in zip(preds, gts):
            r = meter.update(p, g)
            per_sample.append(r)

    summary = meter.summary()
    summary["per_sample"] = per_sample
    return summary


def _bootstrap_ci(deltas: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    ok = deltas[~np.isnan(deltas)]
    if len(ok) < 2:
        return float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    means = [rng.choice(ok, size=len(ok), replace=True).mean() for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare_week2_vs_week4(
    zs_summary: dict,
    lora_summary: dict,
    records: list[dict],
    out_dir: Path,
) -> dict:
    """Tính chênh lệch Dice, IoU, HD95 theo lát & theo ca giữa MedSAM Zero-shot (Tuần 2) và MedSAM-LoRA (Tuần 4)."""
    zs_rows = zs_summary["per_sample"]
    lr_rows = lora_summary["per_sample"]
    n = min(len(zs_rows), len(lr_rows), len(records))

    paired_rows = []
    for i in range(n):
        rec = records[i]
        case_id = rec.get("case_id") or Path(rec["img_path"]).stem.split("_z")[0]
        d_dice = lr_rows[i]["dice"] - zs_rows[i]["dice"]
        d_iou = lr_rows[i]["iou"] - zs_rows[i]["iou"]
        d_hd95 = lr_rows[i]["hd95"] - zs_rows[i]["hd95"]
        paired_rows.append({
            "index": i,
            "case_id": case_id,
            "slice": rec.get("slice", i),
            "zs_dice": zs_rows[i]["dice"],
            "lora_dice": lr_rows[i]["dice"],
            "delta_dice": d_dice,
            "zs_iou": zs_rows[i]["iou"],
            "lora_iou": lr_rows[i]["iou"],
            "delta_iou": d_iou,
            "zs_hd95": zs_rows[i]["hd95"],
            "lora_hd95": lr_rows[i]["hd95"],
            "delta_hd95": d_hd95,
        })

    per_csv = out_dir / "per_image_comparison.csv"
    if paired_rows:
        with open(per_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(paired_rows)

    def _stat_block(metric_key: str, higher_is_better: bool) -> dict:
        zs_v = np.array([r[f"zs_{metric_key}"] for r in paired_rows], dtype=float)
        lr_v = np.array([r[f"lora_{metric_key}"] for r in paired_rows], dtype=float)
        valid = ~(np.isnan(zs_v) | np.isnan(lr_v))
        zs_ok, lr_ok = zs_v[valid], lr_v[valid]
        delta = lr_ok - zs_ok
        ci_low, ci_high = _bootstrap_ci(delta)
        try:
            _, p_val = stats.wilcoxon(lr_ok, zs_ok) if len(delta) > 5 and np.any(delta != 0) else (0.0, 1.0)
        except Exception:
            p_val = float("nan")
        wins = (delta > 0) if higher_is_better else (delta < 0)
        return {
            "n_valid": int(len(delta)),
            "zeroshot_mean": float(zs_ok.mean()) if len(zs_ok) else float("nan"),
            "zeroshot_sd": float(zs_ok.std(ddof=1)) if len(zs_ok) > 1 else float("nan"),
            "zeroshot_median": float(np.median(zs_ok)) if len(zs_ok) else float("nan"),
            "lora_mean": float(lr_ok.mean()) if len(lr_ok) else float("nan"),
            "lora_sd": float(lr_ok.std(ddof=1)) if len(lr_ok) > 1 else float("nan"),
            "lora_median": float(np.median(lr_ok)) if len(lr_ok) else float("nan"),
            "delta_mean": float(delta.mean()) if len(delta) else float("nan"),
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "win_rate": float(wins.mean()) if len(delta) else float("nan"),
            "wilcoxon_p": float(p_val),
        }

    comp = {
        "n_slices": n,
        "dice": _stat_block("dice", higher_is_better=True),
        "iou": _stat_block("iou", higher_is_better=True),
        "hd95": _stat_block("hd95", higher_is_better=False),
        "zeroshot_hd95_undefined": int(zs_summary.get("hd95_n_undefined", 0)),
        "lora_hd95_undefined": int(lora_summary.get("hd95_n_undefined", 0)),
    }

    # Lưu bảng CSV tóm tắt
    sum_csv = out_dir / "comparison_week2_vs_week4.csv"
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["metric", "n_valid", "medsam_zeroshot_mean", "medsam_lora_mean", "delta_mean", "ci95_low", "ci95_high", "win_rate", "wilcoxon_p"])
        for mk in ("dice", "iou", "hd95"):
            b = comp[mk]
            w.writerow([mk.upper(), b["n_valid"], b["zeroshot_mean"], b["lora_mean"], b["delta_mean"], b["ci95_low"], b["ci95_high"], b["win_rate"], b["wilcoxon_p"]])

    (out_dir / "comparison_week2_vs_week4.json").write_text(
        json.dumps(comp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    plot_week4_comparison(paired_rows, comp, out_dir / "week4_dice_hd95_comparison.png")
    return comp


def plot_training_curves(history: list[dict], out_path: Path):
    if len(history) < 1:
        return
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss", marker="o")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss", marker="s")
    axes[0].set_title("Dice + BCE Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["train_dice"] for h in history], label="Train Dice", marker="o")
    axes[1].plot(epochs, [h["val_dice"] for h in history], label="Val Dice", marker="s")
    axes[1].set_title("Segmentation Dice")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, [h["val_iou"] for h in history], label="Val IoU", color="teal", marker="^")
    axes[2].set_title("Validation IoU")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.suptitle("Tuần 4: Huấn luyện MedSAM-LoRA trên BraTS2020", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_week4_comparison(paired_rows: list[dict], comp: dict, out_path: Path):
    if not paired_rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    zs_dice = [r["zs_dice"] for r in paired_rows if not np.isnan(r["zs_dice"])]
    lr_dice = [r["lora_dice"] for r in paired_rows if not np.isnan(r["lora_dice"])]
    bp1 = axes[0].boxplot([zs_dice, lr_dice], patch_artist=True)
    axes[0].set_xticklabels(["MedSAM Zero-shot\n(Tuần 2)", "MedSAM-LoRA\n(Tuần 4)"])
    for patch, color in zip(bp1["boxes"], ["#94A3B8", "#0D9488"]):
        patch.set_facecolor(color)
    axes[0].set_title(
        f"Dice Score (↑ tốt hơn)\n"
        f"ZS={comp['dice']['zeroshot_mean']:.4f} → LoRA={comp['dice']['lora_mean']:.4f} "
        f"(Δ={comp['dice']['delta_mean']:+.4f})"
    )
    axes[0].set_ylabel("Dice Score")
    axes[0].grid(axis="y", alpha=0.3)

    zs_hd = [r["zs_hd95"] for r in paired_rows if not np.isnan(r["zs_hd95"])]
    lr_hd = [r["lora_hd95"] for r in paired_rows if not np.isnan(r["lora_hd95"])]
    bp2 = axes[1].boxplot([zs_hd, lr_hd], patch_artist=True)
    axes[1].set_xticklabels(["MedSAM Zero-shot\n(Tuần 2)", "MedSAM-LoRA\n(Tuần 4)"])
    for patch, color in zip(bp2["boxes"], ["#94A3B8", "#1B365D"]):
        patch.set_facecolor(color)
    axes[1].set_title(
        f"HD95 (↓ tốt hơn, px @1024)\n"
        f"ZS={comp['hd95']['zeroshot_mean']:.2f} → LoRA={comp['hd95']['lora_mean']:.2f} "
        f"(Δ={comp['hd95']['delta_mean']:+.2f})"
    )
    axes[1].set_ylabel("HD95 (pixels)")
    axes[1].grid(axis="y", alpha=0.3)

    plt.suptitle("Đối sánh BraTS2020: MedSAM Zero-shot (Tuần 2) vs MedSAM-LoRA (Tuần 4)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", nargs="+", default=["dataset/brats2020_annotations.json"])
    ap.add_argument("--datasets", nargs="+", default=["brats2020"])
    ap.add_argument("--root", default=None)
    ap.add_argument("--medsam-ckpt", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--no-pretrained", action="store_true", help="Chỉ dùng khi chạy smoke test không có checkpoint")
    ap.add_argument("--no-verify", action="store_true")

    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.1)
    ap.add_argument("--decoder-mode", choices=["full", "lora", "frozen"], default="full")
    ap.add_argument("--no-grad-checkpoint", action="store_true")

    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lr-decoder", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--dice-weight", type=float, default=1.0)
    ap.add_argument("--bce-weight", type=float, default=1.0)
    ap.add_argument("--box-jitter", type=float, default=0.08)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--amp", action="store_true")

    ap.add_argument("--limit", type=int, default=0, help="Giới hạn số mẫu train/val/test (0 = toàn bộ)")
    ap.add_argument("--eval-split", default="test", choices=["val", "test"])
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--skip-zeroshot", action="store_true")
    ap.add_argument("--resume-weights", default=None, help="Nạp trọng số MedSAM-LoRA để tiếp tục hoặc eval-only")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", "--out-dir", dest="out", required=True)
    args = ap.parse_args(argv)

    seed_everything(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    model = MedSAMLoRA(
        medsam_ckpt=args.medsam_ckpt,
        ckpt_dir=args.ckpt_dir,
        pretrained=not args.no_pretrained,
        verify=not args.no_verify,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        decoder_mode=args.decoder_mode,
        grad_checkpoint=not args.no_grad_checkpoint,
    ).to(args.device)
    print("Thông số MedSAM-LoRA:", json.dumps(model.parameter_summary(), ensure_ascii=False))

    if args.resume_weights:
        model.load_checkpoint(args.resume_weights, map_location=args.device)
        print(f"Đã nạp trọng số từ {args.resume_weights}")

    criterion = BinaryDiceBCELoss(dice_weight=args.dice_weight, bce_weight=args.bce_weight)

    if not args.eval_only:
        train_ds = build_tumor_dataset(args.ann, args.datasets, "train", train=True, limit=args.limit, seed=args.seed, root=args.root)
        val_ds = build_tumor_dataset(args.ann, args.datasets, "val", train=False, limit=args.limit, seed=args.seed, root=args.root)
        print(f"Dữ liệu BraTS2020 có u: train={len(train_ds)} | val={len(val_ds)}")

        pin = args.device.startswith("cuda")
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=pin)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)

        optimizer = torch.optim.AdamW(model.param_groups(lr_lora=args.lr_lora, lr_decoder=args.lr_decoder, weight_decay=args.weight_decay))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp and args.device.startswith("cuda"))

        start_ep = 1
        best_dice = -1.0
        patience_cnt = 0
        history = []

        ckpt_file = out_dir / "training_checkpoint.pt"
        if ckpt_file.exists():
            state = torch.load(ckpt_file, map_location=args.device, weights_only=False)
            model.load_state_dict(state["model_trainable"], strict=False)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            if "scaler" in state and scaler.is_enabled():
                scaler.load_state_dict(state["scaler"])
            start_ep = int(state["epoch"]) + 1
            best_dice = float(state["best_dice"])
            patience_cnt = int(state["patience_cnt"])
            history = list(state.get("history", []))
            print(f"🔄 Resume từ epoch {start_ep - 1}, best_val_dice={best_dice:.4f}")

        for ep in range(start_ep, args.epochs + 1):
            t0 = time.time()
            tr = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, args.device,
                amp=args.amp, grad_accum=args.grad_accum, box_jitter=args.box_jitter, grad_clip=args.grad_clip,
            )
            va = evaluate_segmentation(model, val_loader, criterion, args.device, amp=args.amp, compute_hd95=False)
            scheduler.step()

            val_dice = va["dice"]["mean"]
            val_iou = va["iou"]["mean"]
            row = {
                "epoch": ep,
                "train_loss": tr["loss"],
                "train_dice": tr["dice"],
                "val_loss": va["loss"],
                "val_dice": val_dice,
                "val_iou": val_iou,
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": round(time.time() - t0, 1),
            }
            history.append(row)

            star = ""
            if val_dice > best_dice:
                best_dice = val_dice
                patience_cnt = 0
                model.save_checkpoint(out_dir / "best_medsam_lora.pt", extra={"epoch": ep, "val_dice": best_dice})
                star = " ⭐ BEST"
            else:
                patience_cnt += 1

            model.save_checkpoint(out_dir / "latest_medsam_lora.pt", extra={"epoch": ep, "val_dice": val_dice})
            torch.save({
                "epoch": ep,
                "best_dice": best_dice,
                "patience_cnt": patience_cnt,
                "history": history,
                "model_trainable": model.trainable_state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler.is_enabled() else None,
            }, ckpt_file)

            print(
                f"Epoch {ep:3d}/{args.epochs} | train_loss={tr['loss']:.4f} dice={tr['dice']:.4f} | "
                f"val_loss={va['loss']:.4f} dice={val_dice:.4f} iou={val_iou:.4f} | {row['seconds']}s{star}",
                flush=True,
            )
            if patience_cnt >= args.patience:
                print(f"⏹ Early Stopping tại epoch {ep} (không cải thiện {args.patience} epochs).")
                break

        if history:
            with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(history[0].keys()), lineterminator="\n")
                w.writeheader()
                w.writerows(history)
            plot_training_curves(history, out_dir / "training_curves.png")

        best_ckpt = out_dir / "best_medsam_lora.pt"
        if best_ckpt.exists():
            model.load_checkpoint(best_ckpt, map_location=args.device)

    # Đánh giá trên tập eval_split (test) với đầy đủ Dice, IoU, HD95
    eval_ds = build_tumor_dataset(args.ann, args.datasets, args.eval_split, train=False, limit=args.limit, seed=args.seed, root=args.root)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=args.device.startswith("cuda"))
    print(f"\n📊 Đánh giá MedSAM-LoRA trên split={args.eval_split} (n={len(eval_ds)})...")
    lora_res = evaluate_segmentation(model, eval_loader, criterion, args.device, amp=args.amp, compute_hd95=True)
    print(
        f"  MedSAM-LoRA (Tuần 4): Dice={lora_res['dice']['mean']:.4f}±{lora_res['dice']['sd']:.4f} | "
        f"IoU={lora_res['iou']['mean']:.4f} | HD95={lora_res['hd95']['mean']:.2f}px (undef={lora_res['hd95_n_undefined']})"
    )

    lora_clean = {k: v for k, v in lora_res.items() if k != "per_sample"}
    (out_dir / f"medsam_lora_{args.eval_split}_metrics.json").write_text(
        json.dumps(lora_clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if not args.skip_zeroshot:
        print(f"📊 Đánh giá MedSAM Zero-shot (Tuần 2) trên cùng split={args.eval_split} (n={len(eval_ds)})...")
        zs_sam = _load_sam_vit_b(
            medsam_ckpt=args.medsam_ckpt,
            ckpt_dir=args.ckpt_dir,
            pretrained=not args.no_pretrained,
            verify=not args.no_verify,
        ).to(args.device)
        zs_res = evaluate_zeroshot_medsam(zs_sam, eval_loader, args.device, amp=args.amp, threshold=model.threshold)
        print(
            f"  MedSAM Zero-shot (Tuần 2): Dice={zs_res['dice']['mean']:.4f}±{zs_res['dice']['sd']:.4f} | "
            f"IoU={zs_res['iou']['mean']:.4f} | HD95={zs_res['hd95']['mean']:.2f}px (undef={zs_res['hd95_n_undefined']})"
        )
        comp = compare_week2_vs_week4(zs_res, lora_res, eval_ds.records, out_dir)
        print("\n=== CẢI THIỆN TUẦN 4 (MedSAM-LoRA) SO VỚI TUẦN 2 (MedSAM Zero-shot) ===")
        print(f"  Δ Dice : {comp['dice']['delta_mean']:+.4f} (CI95 [{comp['dice']['ci95_low']:+.4f}, {comp['dice']['ci95_high']:+.4f}], win={comp['dice']['win_rate']*100:.1f}%, p={comp['dice']['wilcoxon_p']:.3e})")
        print(f"  Δ IoU  : {comp['iou']['delta_mean']:+.4f} (CI95 [{comp['iou']['ci95_low']:+.4f}, {comp['iou']['ci95_high']:+.4f}], win={comp['iou']['win_rate']*100:.1f}%, p={comp['iou']['wilcoxon_p']:.3e})")
        print(f"  Δ HD95 : {comp['hd95']['delta_mean']:+.2f}px (CI95 [{comp['hd95']['ci95_low']:+.2f}, {comp['hd95']['ci95_high']:+.2f}], win={comp['hd95']['win_rate']*100:.1f}%, p={comp['hd95']['wilcoxon_p']:.3e})")

    print(f"\n✅ Hoàn tất! Kết quả lưu tại: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
