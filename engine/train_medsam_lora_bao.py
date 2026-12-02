"""Huấn luyện và đánh giá MedSAM-LoRA trên BraTS2020 (Tuần 4) + đối sánh Dice & HD95 với MedSAM Zero-shot (Tuần 2).

Sử dụng chung kiến trúc `MedSamLoRA` (LoRA r=8, α=16 trên 12 tầng Q/V Image Encoder + mở khóa Mask Decoder),
hàm mất mát `SegmentationLoss` (`0.5 * L_Dice + 0.5 * L_Focal/BCE`) và `Box Jittering ±10px` (hệ 1024) của `dev`.

Ví dụ sử dụng:
    python -m engine.train_medsam_lora_bao \
        --ann dataset/brats2020_annotations.json \
        --medsam-ckpt checkpoints/medsam_vit_b.pth \
        --epochs 10 --batch-size 2 --grad-accum 8 --amp \
        --eval-split test --out runs/medsam_lora_brats
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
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
from torch.utils.checkpoint import checkpoint as grad_checkpoint_fn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from data.unified_dataset import UnifiedBrainMRIDataset  # noqa: E402
from models.medsam_lora import MedSamLoRA, jitter_boxes  # noqa: E402
from utils.checkpoints import CHECKPOINTS, checkpoint_path, md5sum  # noqa: E402
from utils.losses import SegmentationLoss  # noqa: E402
from utils.metrics import dice_score, hd95, iou_score  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def extract_case_id(record: dict) -> str:
    """Trích xuất mã ca bệnh từ bản ghi annotation (hỗ trợ cả BraTS20_Training_XXX và volume_XXX)."""
    if record.get("case_id"):
        return str(record["case_id"])
    if record.get("volume") is not None:
        return f"volume_{record['volume']}"
    stem = Path(str(record.get("img_path", "unknown"))).stem
    for sep in ("_z", "_slice_"):
        if sep in stem:
            return stem.split(sep)[0]
    return stem


def preprocess_minmax_batch(images: torch.Tensor) -> torch.Tensor:
    """Chuẩn hóa min-max theo từng ảnh về [0, 1] cho tensor (B, 3, H, W), đồng nhất với MedSAM Tuần 2."""
    x = images.float()
    b = x.shape[0]
    flat = x.reshape(b, -1)
    mn = flat.min(dim=1).values.view(b, 1, 1, 1)
    mx = flat.max(dim=1).values.view(b, 1, 1, 1)
    denom = (mx - mn).clamp(min=1e-8)
    return (x - mn) / denom


def fast_exact_hd95(pred: np.ndarray, gt: np.ndarray, spacing: float = 1.0) -> float:
    """Tính HD95 chính xác tuyệt đối trên vùng bao hợp nhất (pred | gt) có đệm 1 pixel."""
    p = np.asarray(pred).astype(bool)
    g = np.asarray(gt).astype(bool)
    p_any = bool(p.any())
    g_any = bool(g.any())
    if not p_any and not g_any:
        return 0.0
    if not p_any or not g_any:
        return float("nan")
    union = p | g
    ys = np.flatnonzero(union.any(axis=1))
    xs = np.flatnonzero(union.any(axis=0))
    y0 = max(0, int(ys[0]) - 1)
    y1 = min(p.shape[0], int(ys[-1]) + 2)
    x0 = max(0, int(xs[0]) - 1)
    x1 = min(p.shape[1], int(xs[-1]) + 2)
    return hd95(p[y0:y1, x0:x1], g[y0:y1, x0:x1], spacing=spacing)


def _has_valid_gt_box(record: dict) -> bool:
    box = record.get("gt_box")
    if box is None:
        return True
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    return float(box[2]) > float(box[0]) and float(box[3]) > float(box[1])


class IndexedSegDataset(Dataset):
    """Bọc UnifiedBrainMRIDataset để đính kèm chỉ số mẫu, mã ca bệnh và tên lát cắt vào từng batch."""

    def __init__(self, base: UnifiedBrainMRIDataset):
        self.base = base
        self.records = base.records

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        item = self.base[idx]
        rec = self.records[idx]
        item["sample_idx"] = int(idx)
        item["case_id"] = extract_case_id(rec)
        item["slice_id"] = int(rec.get("slice", idx))
        item["img_path"] = str(rec.get("img_path", ""))
        return item


def build_tumor_dataset(
    ann_files: list[str],
    datasets: list[str],
    split: str,
    train: bool,
    limit: int = 0,
    seed: int = 42,
    root: str | None = None,
) -> IndexedSegDataset:
    ds_filter = None if (datasets and "all" in [d.lower() for d in datasets]) else datasets
    ds = UnifiedBrainMRIDataset(ann_files, train=train, datasets=ds_filter, split=split, root=root)
    ds.records = [
        r
        for r in ds.records
        if r.get("has_mask")
        and r.get("mask_path")
        and int(r.get("has_tumor", 0)) == 1
        and _has_valid_gt_box(r)
    ]
    if limit and len(ds.records) > limit:
        rng = np.random.RandomState(seed)
        keep = sorted(rng.choice(len(ds.records), limit, replace=False))
        ds.records = [ds.records[i] for i in keep]
    if not ds.records:
        raise SystemExit(f"Không có mẫu có u + mask hợp lệ cho datasets={datasets}, split={split}.")
    return IndexedSegDataset(ds)


def load_zeroshot_sam(
    medsam_ckpt: str | Path | None = None,
    ckpt_dir: str | Path | None = None,
    pretrained: bool = True,
    verify: bool = True,
) -> torch.nn.Module:
    from segment_anything import sam_model_registry

    sam = sam_model_registry["vit_b"](checkpoint=None)
    if not pretrained:
        return sam
    path = Path(medsam_ckpt) if medsam_ckpt is not None else checkpoint_path("medsam", ckpt_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Thiếu checkpoint MedSAM tại {path}. Chạy `python -m utils.checkpoints --only medsam` "
            "hoặc truyền `--medsam-ckpt`."
        )
    if verify and medsam_ckpt is None and md5sum(path) != CHECKPOINTS["medsam"]["md5"]:
        raise RuntimeError(f"MD5 của {path.name} không khớp bản chuẩn MedSAM.")
    sam.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return sam


def forward_sam_boxes(
    sam_module: torch.nn.Module,
    images_1024: torch.Tensor,
    boxes_1024: torch.Tensor,
    grad_checkpoint: bool = False,
    training_mode: bool = False,
) -> torch.Tensor:
    """Chạy chung Image Encoder + Prompt Encoder + Mask Decoder và nội suy logit về kích thước ảnh đầu vào."""
    x = preprocess_minmax_batch(images_1024)
    enc = sam_module.image_encoder
    if grad_checkpoint and training_mode:
        h = enc.patch_embed(x)
        if enc.pos_embed is not None:
            h = h + enc.pos_embed
        if not h.requires_grad:
            h = h.detach().requires_grad_(True)
        for blk in enc.blocks:
            h = grad_checkpoint_fn(blk, h, use_reentrant=False)
        embed = enc.neck(h.permute(0, 3, 1, 2))
    else:
        embed = enc(x)

    dense_pe = sam_module.prompt_encoder.get_dense_pe()
    low_res_list = []
    for i in range(x.shape[0]):
        box_i = boxes_1024[i : i + 1].float()[:, None, :]
        with torch.no_grad():
            sparse_i, dense_i = sam_module.prompt_encoder(points=None, boxes=box_i, masks=None)
        low_i, _ = sam_module.mask_decoder(
            image_embeddings=embed[i : i + 1],
            image_pe=dense_pe,
            sparse_prompt_embeddings=sparse_i,
            dense_prompt_embeddings=dense_i,
            multimask_output=False,
        )
        low_res_list.append(low_i)

    low_res = torch.cat(low_res_list, dim=0)
    return F.interpolate(low_res, size=images_1024.shape[-2:], mode="bilinear", align_corners=False)


def train_one_epoch(
    model: MedSamLoRA,
    loader: DataLoader,
    criterion: SegmentationLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: str,
    amp: bool,
    grad_accum: int,
    box_jitter_px: float,
    grad_clip: float,
    grad_checkpoint: bool,
    threshold: float = 0.5,
    log_every: int = 50,
) -> dict:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    loss_sum, dice_loss_sum, pixel_loss_sum, n = 0.0, 0.0, 0.0, 0
    dice_vals: list[float] = []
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

        if box_jitter_px > 0.0:
            boxes = jitter_boxes(boxes, max_px=box_jitter_px, img_size=img.shape[-1])

        with torch.amp.autocast("cuda", enabled=amp and device.startswith("cuda")):
            logits = forward_sam_boxes(
                model.sam, img, boxes, grad_checkpoint=grad_checkpoint, training_mode=True
            )
            loss_dict = criterion(logits[:, 0], gt_mask)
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
        pixel_loss_sum += float(loss_dict["pixel_loss"].item()) * bsz
        n += bsz

        with torch.no_grad():
            preds = (torch.sigmoid(logits[:, 0]) > threshold).cpu().numpy()
            gts = (gt_mask > 0).cpu().numpy()
            for p, g in zip(preds, gts):
                dice_vals.append(dice_score(p, g))

        if log_every > 0 and (step % log_every == 0 or step == len(loader)):
            print(
                f"  [Train] step {step}/{len(loader)} | loss={loss_sum / max(n, 1):.4f} "
                f"| dice={np.mean(dice_vals):.4f} | {time.time() - t0:.1f}s",
                flush=True,
            )

    return {
        "loss": loss_sum / max(n, 1),
        "dice_loss": dice_loss_sum / max(n, 1),
        "pixel_loss": pixel_loss_sum / max(n, 1),
        "dice": float(np.mean(dice_vals)) if dice_vals else 0.0,
        "n": n,
    }


def summarize_per_sample_rows(rows: list[dict]) -> dict:
    """Tổng hợp thống kê từ danh sách kết quả theo từng lát cắt."""
    dices = np.array([float(r["dice"]) for r in rows], dtype=float)
    ious = np.array([float(r["iou"]) for r in rows], dtype=float)
    hds = np.array([float(r["hd95"]) for r in rows], dtype=float)
    valid_hd = hds[~np.isnan(hds)]

    def _agg(arr: np.ndarray) -> dict:
        if len(arr) == 0:
            return {"mean": float("nan"), "sd": float("nan"), "median": float("nan")}
        return {
            "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "median": float(np.median(arr)),
        }

    return {
        "n": int(len(rows)),
        "n_pred_empty": int(sum(bool(r.get("pred_empty", False)) for r in rows)),
        "hd95_n_valid": int(len(valid_hd)),
        "hd95_n_undefined": int(len(hds) - len(valid_hd)),
        "dice": _agg(dices),
        "iou": _agg(ious),
        "hd95": _agg(valid_hd),
    }


@torch.no_grad()
def evaluate_sam_module(
    sam_module: torch.nn.Module,
    loader: DataLoader,
    device: str,
    criterion: SegmentationLoss | None = None,
    amp: bool = False,
    compute_hd95: bool = True,
    threshold: float = 0.5,
    log_every: int = 100,
) -> dict:
    """Đánh giá thống nhất cho cả MedSAM Zero-shot và MedSAM-LoRA trên cùng DataLoader."""
    sam_module.eval()
    rows: list[dict] = []
    loss_sum, n = 0.0, 0
    t0 = time.time()

    for step, batch in enumerate(loader, start=1):
        img = batch["image_1024"].to(device, non_blocking=True)
        gt_mask = batch["gt_mask"].to(device, non_blocking=True)
        boxes = batch["gt_box"].to(device, non_blocking=True)
        has_box = batch["has_box"].to(device, non_blocking=True)
        sample_indices = batch["sample_idx"]
        case_ids = batch["case_id"]
        slice_ids = batch["slice_id"]
        img_paths = batch["img_path"]

        valid_mask = has_box.bool().cpu().numpy()
        if not bool(valid_mask.any()):
            continue

        valid_t = has_box.bool()
        if not bool(valid_t.all()):
            img = img[valid_t]
            gt_mask = gt_mask[valid_t]
            boxes = boxes[valid_t]

        kept_positions = [i for i, ok in enumerate(valid_mask) if ok]

        with torch.amp.autocast("cuda", enabled=amp and device.startswith("cuda")):
            logits = forward_sam_boxes(sam_module, img, boxes, grad_checkpoint=False, training_mode=False)
            if criterion is not None:
                loss_sum += float(criterion(logits[:, 0], gt_mask)["loss"].item()) * img.shape[0]

        preds = (torch.sigmoid(logits[:, 0]) > threshold).cpu().numpy()
        gts = (gt_mask > 0).cpu().numpy()

        for local_i, orig_i in enumerate(kept_positions):
            p, g = preds[local_i], gts[local_i]
            hd_val = fast_exact_hd95(p, g, spacing=1.0) if compute_hd95 else float("nan")
            rows.append(
                {
                    "sample_idx": int(sample_indices[orig_i]),
                    "case_id": str(case_ids[orig_i]),
                    "slice": int(slice_ids[orig_i]),
                    "img_path": str(img_paths[orig_i]),
                    "dice": float(dice_score(p, g)),
                    "iou": float(iou_score(p, g)),
                    "hd95": float(hd_val),
                    "pred_empty": int(not p.any()),
                    "gt_empty": int(not g.any()),
                }
            )
        n += img.shape[0]

        if log_every > 0 and (step % log_every == 0 or step == len(loader)):
            print(f"  [Eval] step {step}/{len(loader)} | samples={n} | {time.time() - t0:.1f}s", flush=True)

    summary = summarize_per_sample_rows(rows)
    summary["loss"] = loss_sum / max(n, 1) if criterion is not None else float("nan")
    summary["per_sample"] = rows
    return summary


def save_per_sample_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fieldnames = ["sample_idx", "case_id", "slice", "img_path", "dice", "iou", "hd95", "pred_empty", "gt_empty"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load_per_sample_csv(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "sample_idx": int(r["sample_idx"]),
                    "case_id": str(r["case_id"]),
                    "slice": int(r["slice"]),
                    "img_path": str(r["img_path"]),
                    "dice": float(r["dice"]),
                    "iou": float(r["iou"]),
                    "hd95": float(r["hd95"]),
                    "pred_empty": int(r["pred_empty"]),
                    "gt_empty": int(r["gt_empty"]),
                }
            )
    return rows


def _bootstrap_ci(deltas: np.ndarray, n_boot: int = 5000, seed: int = 42) -> tuple[float, float]:
    ok = deltas[~np.isnan(deltas)]
    if len(ok) < 2:
        return float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(ok), size=(n_boot, len(ok)))
    means = ok[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _paired_stat_block(
    zs_v: np.ndarray,
    lr_v: np.ndarray,
    higher_is_better: bool,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict:
    valid = ~(np.isnan(zs_v) | np.isnan(lr_v))
    zs_ok, lr_ok = zs_v[valid], lr_v[valid]
    delta = lr_ok - zs_ok
    ci_low, ci_high = _bootstrap_ci(delta, n_boot=n_boot, seed=seed)
    try:
        _, p_val = stats.wilcoxon(lr_ok, zs_ok) if len(delta) >= 5 and np.any(delta != 0) else (0.0, 1.0)
    except Exception:
        p_val = float("nan")
    wins = (delta > 0) if higher_is_better else (delta < 0)
    return {
        "n_valid": int(len(delta)),
        "zeroshot_mean": float(zs_ok.mean()) if len(zs_ok) else float("nan"),
        "zeroshot_sd": float(zs_ok.std(ddof=1)) if len(zs_ok) > 1 else 0.0,
        "zeroshot_median": float(np.median(zs_ok)) if len(zs_ok) else float("nan"),
        "lora_mean": float(lr_ok.mean()) if len(lr_ok) else float("nan"),
        "lora_sd": float(lr_ok.std(ddof=1)) if len(lr_ok) > 1 else 0.0,
        "lora_median": float(np.median(lr_ok)) if len(lr_ok) else float("nan"),
        "delta_mean": float(delta.mean()) if len(delta) else float("nan"),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "win_rate": float(wins.mean()) if len(delta) else float("nan"),
        "wilcoxon_p": float(p_val),
    }


def compare_week2_vs_week4(
    zs_rows: list[dict],
    lora_rows: list[dict],
    out_dir: Path,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict:
    """Đối sánh ghép cặp theo sample_idx giữa MedSAM Zero-shot (Tuần 2) và MedSAM-LoRA (Tuần 4).

    Tính đầy đủ hai mức:
      - `case_level`: gộp theo mã ca bệnh `case_id` (Bootstrap 95% CI 5.000 lần & Wilcoxon ghép cặp theo ca).
      - `slice_level`: trung bình trực tiếp trên từng lát cắt có u.
    """
    zs_by_idx = {int(r["sample_idx"]): r for r in zs_rows}
    lr_by_idx = {int(r["sample_idx"]): r for r in lora_rows}
    common_ids = sorted(set(zs_by_idx.keys()) & set(lr_by_idx.keys()))
    if not common_ids:
        raise ValueError("Không có mẫu trùng khớp giữa kết quả Zero-shot và MedSAM-LoRA.")

    paired_rows = []
    by_case: dict[str, list[dict]] = defaultdict(list)
    for sid in common_ids:
        zr = zs_by_idx[sid]
        lr = lr_by_idx[sid]
        case_id = str(lr["case_id"])
        row = {
            "sample_idx": sid,
            "case_id": case_id,
            "slice": int(lr["slice"]),
            "img_path": str(lr["img_path"]),
            "zs_dice": float(zr["dice"]),
            "lora_dice": float(lr["dice"]),
            "delta_dice": float(lr["dice"]) - float(zr["dice"]),
            "zs_iou": float(zr["iou"]),
            "lora_iou": float(lr["iou"]),
            "delta_iou": float(lr["iou"]) - float(zr["iou"]),
            "zs_hd95": float(zr["hd95"]),
            "lora_hd95": float(lr["hd95"]),
            "delta_hd95": float(lr["hd95"]) - float(zr["hd95"]),
        }
        paired_rows.append(row)
        by_case[case_id].append(row)

    with open(out_dir / "per_image_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(paired_rows)

    case_rows = []
    for case_id in sorted(by_case.keys()):
        items = by_case[case_id]
        zs_d = float(np.mean([x["zs_dice"] for x in items]))
        lr_d = float(np.mean([x["lora_dice"] for x in items]))
        zs_i = float(np.mean([x["zs_iou"] for x in items]))
        lr_i = float(np.mean([x["lora_iou"] for x in items]))
        zs_h_vals = [x["zs_hd95"] for x in items if not np.isnan(x["zs_hd95"])]
        lr_h_vals = [x["lora_hd95"] for x in items if not np.isnan(x["lora_hd95"])]
        zs_h = float(np.mean(zs_h_vals)) if zs_h_vals else float("nan")
        lr_h = float(np.mean(lr_h_vals)) if lr_h_vals else float("nan")
        case_rows.append(
            {
                "case_id": case_id,
                "n_slices": len(items),
                "zs_dice": zs_d,
                "lora_dice": lr_d,
                "delta_dice": lr_d - zs_d,
                "zs_iou": zs_i,
                "lora_iou": lr_i,
                "delta_iou": lr_i - zs_i,
                "zs_hd95": zs_h,
                "lora_hd95": lr_h,
                "delta_hd95": lr_h - zs_h,
            }
        )

    with open(out_dir / "per_case_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(case_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(case_rows)

    def _build_level(rows_src: list[dict]) -> dict:
        out = {}
        for mk, higher in (("dice", True), ("iou", True), ("hd95", False)):
            zs_v = np.array([r[f"zs_{mk}"] for r in rows_src], dtype=float)
            lr_v = np.array([r[f"lora_{mk}"] for r in rows_src], dtype=float)
            out[mk] = _paired_stat_block(zs_v, lr_v, higher_is_better=higher, n_boot=n_boot, seed=seed)
        return out

    case_stats = _build_level(case_rows)
    slice_stats = _build_level(paired_rows)

    comp = {
        "n_cases": int(len(case_rows)),
        "n_slices": int(len(paired_rows)),
        "n_bootstrap": int(n_boot),
        "primary_inference_level": "case_level",
        "case_level": case_stats,
        "slice_level": slice_stats,
        "zeroshot_hd95_undefined": int(sum(np.isnan(r["zs_hd95"]) for r in paired_rows)),
        "lora_hd95_undefined": int(sum(np.isnan(r["lora_hd95"]) for r in paired_rows)),
    }

    with open(out_dir / "comparison_week2_vs_week4.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "level",
                "metric",
                "n_valid",
                "medsam_zeroshot_mean",
                "medsam_zeroshot_sd",
                "medsam_lora_mean",
                "medsam_lora_sd",
                "delta_mean",
                "ci95_low",
                "ci95_high",
                "win_rate",
                "wilcoxon_p",
            ]
        )
        for level_name, block in (("case_level", case_stats), ("slice_level", slice_stats)):
            for mk in ("dice", "iou", "hd95"):
                b = block[mk]
                w.writerow(
                    [
                        level_name,
                        mk.upper(),
                        b["n_valid"],
                        b["zeroshot_mean"],
                        b["zeroshot_sd"],
                        b["lora_mean"],
                        b["lora_sd"],
                        b["delta_mean"],
                        b["ci95_low"],
                        b["ci95_high"],
                        b["win_rate"],
                        b["wilcoxon_p"],
                    ]
                )

    (out_dir / "comparison_week2_vs_week4.json").write_text(
        json.dumps(comp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    plot_week4_comparison(case_rows, comp, out_dir / "week4_dice_hd95_comparison.png")
    return comp


def plot_training_curves(history: list[dict], out_path: Path) -> None:
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss", marker="o")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss", marker="s")
    axes[0].set_title("Segmentation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["train_dice"] for h in history], label="Train Dice", marker="o")
    axes[1].plot(epochs, [h["val_dice"] for h in history], label="Val Dice", marker="s")
    axes[1].set_title("Segmentation Dice")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, [h["val_iou"] for h in history], label="Val IoU", color="#0D9488", marker="^")
    axes[2].set_title("Validation IoU")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.suptitle("Tuần 4: Huấn luyện MedSAM-LoRA trên BraTS2020", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_week4_comparison(case_rows: list[dict], comp: dict, out_path: Path) -> None:
    if not case_rows:
        return
    cs = comp["case_level"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))

    zs_dice = [r["zs_dice"] for r in case_rows if not np.isnan(r["zs_dice"])]
    lr_dice = [r["lora_dice"] for r in case_rows if not np.isnan(r["lora_dice"])]
    bp1 = axes[0].boxplot([zs_dice, lr_dice], patch_artist=True, widths=0.45)
    axes[0].set_xticklabels(["MedSAM Zero-shot\n(Tuần 2)", "MedSAM-LoRA\n(Tuần 4)"])
    for patch, color in zip(bp1["boxes"], ["#94A3B8", "#0D9488"]):
        patch.set_facecolor(color)
    axes[0].set_title(
        f"Dice theo ca bệnh (n={cs['dice']['n_valid']}, ↑ tốt hơn)\n"
        f"ZS={cs['dice']['zeroshot_mean']:.4f} → LoRA={cs['dice']['lora_mean']:.4f} "
        f"(Δ={cs['dice']['delta_mean']:+.4f}, p={cs['dice']['wilcoxon_p']:.2e})"
    )
    axes[0].set_ylabel("Case-level Dice Score")
    axes[0].grid(axis="y", alpha=0.3)

    zs_hd = [r["zs_hd95"] for r in case_rows if not np.isnan(r["zs_hd95"])]
    lr_hd = [r["lora_hd95"] for r in case_rows if not np.isnan(r["lora_hd95"])]
    bp2 = axes[1].boxplot([zs_hd, lr_hd], patch_artist=True, widths=0.45)
    axes[1].set_xticklabels(["MedSAM Zero-shot\n(Tuần 2)", "MedSAM-LoRA\n(Tuần 4)"])
    for patch, color in zip(bp2["boxes"], ["#94A3B8", "#1B365D"]):
        patch.set_facecolor(color)
    axes[1].set_title(
        f"HD95 theo ca bệnh (n={cs['hd95']['n_valid']}, ↓ tốt hơn, px @1024)\n"
        f"ZS={cs['hd95']['zeroshot_mean']:.2f} → LoRA={cs['hd95']['lora_mean']:.2f} "
        f"(Δ={cs['hd95']['delta_mean']:+.2f} px, p={cs['hd95']['wilcoxon_p']:.2e})"
    )
    axes[1].set_ylabel("Case-level HD95 (px @1024)")
    axes[1].grid(axis="y", alpha=0.3)

    plt.suptitle("Đối sánh BraTS2020 (Case-level): MedSAM Zero-shot (Tuần 2) vs MedSAM-LoRA (Tuần 4)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", nargs="+", default=["dataset/brats2020_annotations.json"])
    ap.add_argument("--datasets", nargs="+", default=["brats2020"])
    ap.add_argument("--root", default=None)
    ap.add_argument("--medsam-ckpt", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--no-pretrained", action="store_true", help="Khởi tạo trọng số ngẫu nhiên cho smoke test")
    ap.add_argument("--no-verify", action="store_true")

    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--no-grad-checkpoint", action="store_true")

    ap.add_argument("--loss-mode", choices=["focal", "bce"], default="focal")
    ap.add_argument("--dice-weight", type=float, default=0.5)
    ap.add_argument("--pixel-weight", type=float, default=0.5)
    ap.add_argument("--box-jitter", type=float, default=10.0, help="Box Jittering ±px trong hệ tọa độ 1024x1024")

    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lr-decoder", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--amp", action="store_true")

    ap.add_argument("--limit", type=int, default=0, help="Giới hạn số mẫu mỗi split (0 = toàn bộ)")
    ap.add_argument("--eval-split", default="test", choices=["val", "test"])
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--skip-zeroshot", action="store_true")
    ap.add_argument("--overwrite-eval", action="store_true", help="Chạy lại eval kể cả khi đã có cache CSV")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--resume-weights", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", "--out-dir", dest="out", required=True)
    args = ap.parse_args(argv)

    seed_everything(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    base_sam = load_zeroshot_sam(
        medsam_ckpt=args.medsam_ckpt,
        ckpt_dir=args.ckpt_dir,
        pretrained=not args.no_pretrained,
        verify=not args.no_verify,
    )
    model = MedSamLoRA(
        base_sam,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    ).to(args.device)
    print("Thông số MedSAM-LoRA:", json.dumps(model.param_counts(), ensure_ascii=False))

    if args.resume_weights:
        model.load_checkpoint(args.resume_weights, map_location=args.device)
        print(f"Đã nạp trọng số từ {args.resume_weights}")

    criterion = SegmentationLoss(
        mode=args.loss_mode,
        dice_weight=args.dice_weight,
        pixel_weight=args.pixel_weight,
    )
    use_grad_ckpt = not args.no_grad_checkpoint

    if not args.eval_only:
        train_ds = build_tumor_dataset(args.ann, args.datasets, "train", train=True, limit=args.limit, seed=args.seed, root=args.root)
        val_ds = build_tumor_dataset(args.ann, args.datasets, "val", train=False, limit=args.limit, seed=args.seed, root=args.root)
        print(f"Dữ liệu BraTS2020 có u: train={len(train_ds)} | val={len(val_ds)}")

        pin = args.device.startswith("cuda")
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=pin)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)

        optimizer = torch.optim.AdamW(
            model.param_groups(lr_lora=args.lr_lora, lr_decoder=args.lr_decoder, weight_decay=args.weight_decay)
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp and args.device.startswith("cuda"))

        start_ep = 1
        best_dice = -1.0
        patience_cnt = 0
        history: list[dict] = []

        ckpt_file = out_dir / "training_checkpoint.pt"
        if ckpt_file.exists():
            state = torch.load(ckpt_file, map_location=args.device, weights_only=False)
            model.load_state_dict(state["model_trainable"], strict=False)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            if state.get("scaler") is not None and scaler.is_enabled():
                scaler.load_state_dict(state["scaler"])
            start_ep = int(state["epoch"]) + 1
            best_dice = float(state["best_dice"])
            patience_cnt = int(state["patience_cnt"])
            history = list(state.get("history", []))
            print(f"Resume từ epoch {start_ep - 1}, best_val_dice={best_dice:.4f}")

        for ep in range(start_ep, args.epochs + 1):
            t0 = time.time()
            tr = train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler,
                device=args.device,
                amp=args.amp,
                grad_accum=args.grad_accum,
                box_jitter_px=args.box_jitter,
                grad_clip=args.grad_clip,
                grad_checkpoint=use_grad_ckpt,
                threshold=args.threshold,
            )
            va = evaluate_sam_module(
                model.sam,
                val_loader,
                device=args.device,
                criterion=criterion,
                amp=args.amp,
                compute_hd95=False,
                threshold=args.threshold,
            )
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
                star = " *BEST*"
            else:
                patience_cnt += 1

            model.save_checkpoint(out_dir / "latest_medsam_lora.pt", extra={"epoch": ep, "val_dice": val_dice})
            torch.save(
                {
                    "epoch": ep,
                    "best_dice": best_dice,
                    "patience_cnt": patience_cnt,
                    "history": history,
                    "model_trainable": model.trainable_state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                },
                ckpt_file,
            )

            print(
                f"Epoch {ep:3d}/{args.epochs} | train_loss={tr['loss']:.4f} dice={tr['dice']:.4f} | "
                f"val_loss={va['loss']:.4f} dice={val_dice:.4f} iou={val_iou:.4f} | {row['seconds']}s{star}",
                flush=True,
            )
            if args.patience > 0 and patience_cnt >= args.patience:
                print(f"Early Stopping tại epoch {ep} (không cải thiện {args.patience} epochs).")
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

    eval_ds = build_tumor_dataset(
        args.ann, args.datasets, args.eval_split, train=False, limit=args.limit, seed=args.seed, root=args.root
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
    )

    lora_cache = out_dir / f"medsam_lora_{args.eval_split}_per_sample.csv"
    if lora_cache.exists() and not args.overwrite_eval:
        lora_rows = load_per_sample_csv(lora_cache)
        lora_res = summarize_per_sample_rows(lora_rows)
        print(f"\nNạp cache đánh giá MedSAM-LoRA từ {lora_cache} (n={len(lora_rows)}).")
    else:
        print(f"\nĐánh giá MedSAM-LoRA trên split={args.eval_split} (n={len(eval_ds)})...")
        lora_res = evaluate_sam_module(
            model.sam,
            eval_loader,
            device=args.device,
            criterion=criterion,
            amp=args.amp,
            compute_hd95=True,
            threshold=args.threshold,
        )
        lora_rows = lora_res.pop("per_sample")
        save_per_sample_csv(lora_rows, lora_cache)

    print(
        f"  MedSAM-LoRA (Tuần 4): Dice={lora_res['dice']['mean']:.4f}±{lora_res['dice']['sd']:.4f} | "
        f"IoU={lora_res['iou']['mean']:.4f} | HD95={lora_res['hd95']['mean']:.2f}px (undef={lora_res['hd95_n_undefined']})"
    )
    (out_dir / f"medsam_lora_{args.eval_split}_metrics.json").write_text(
        json.dumps(lora_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if not args.skip_zeroshot:
        zs_cache = out_dir / f"medsam_zeroshot_{args.eval_split}_per_sample.csv"
        if zs_cache.exists() and not args.overwrite_eval:
            zs_rows = load_per_sample_csv(zs_cache)
            zs_res = summarize_per_sample_rows(zs_rows)
            print(f"Nạp cache đánh giá MedSAM Zero-shot từ {zs_cache} (n={len(zs_rows)}).")
        else:
            print(f"Đánh giá MedSAM Zero-shot (Tuần 2) trên cùng split={args.eval_split} (n={len(eval_ds)})...")
            zs_sam = load_zeroshot_sam(
                medsam_ckpt=args.medsam_ckpt,
                ckpt_dir=args.ckpt_dir,
                pretrained=not args.no_pretrained,
                verify=not args.no_verify,
            ).to(args.device)
            zs_res = evaluate_sam_module(
                zs_sam,
                eval_loader,
                device=args.device,
                criterion=None,
                amp=args.amp,
                compute_hd95=True,
                threshold=args.threshold,
            )
            zs_rows = zs_res.pop("per_sample")
            save_per_sample_csv(zs_rows, zs_cache)

        print(
            f"  MedSAM Zero-shot (Tuần 2): Dice={zs_res['dice']['mean']:.4f}±{zs_res['dice']['sd']:.4f} | "
            f"IoU={zs_res['iou']['mean']:.4f} | HD95={zs_res['hd95']['mean']:.2f}px (undef={zs_res['hd95_n_undefined']})"
        )
        (out_dir / f"medsam_zeroshot_{args.eval_split}_metrics.json").write_text(
            json.dumps(zs_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        comp = compare_week2_vs_week4(zs_rows, lora_rows, out_dir, n_boot=args.n_boot, seed=args.seed)
        cs = comp["case_level"]
        sl = comp["slice_level"]
        print(f"\n=== ĐỐI SÁNH TUẦN 4 (MedSAM-LoRA) VS TUẦN 2 (MedSAM Zero-shot) — {comp['n_cases']} ca / {comp['n_slices']} lát ===")
        print(
            f"  [Case-level]  ΔDice={cs['dice']['delta_mean']:+.4f} "
            f"(CI95 [{cs['dice']['ci95_low']:+.4f}, {cs['dice']['ci95_high']:+.4f}], win={cs['dice']['win_rate']*100:.1f}%, p={cs['dice']['wilcoxon_p']:.3e})"
        )
        print(
            f"  [Case-level]  ΔHD95={cs['hd95']['delta_mean']:+.2f}px "
            f"(CI95 [{cs['hd95']['ci95_low']:+.2f}, {cs['hd95']['ci95_high']:+.2f}], win={cs['hd95']['win_rate']*100:.1f}%, p={cs['hd95']['wilcoxon_p']:.3e})"
        )
        print(
            f"  [Slice-level] ΔDice={sl['dice']['delta_mean']:+.4f} | ΔIoU={sl['iou']['delta_mean']:+.4f} | ΔHD95={sl['hd95']['delta_mean']:+.2f}px"
        )

    print(f"\nHoàn tất. Kết quả lưu tại: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
