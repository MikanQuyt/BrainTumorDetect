"""Huấn luyện và đánh giá MedSAM-LoRA trên BraTS2020 (Tuần 4) + đối sánh Dice & HD95 với MedSAM Zero-shot (Tuần 2).

Sử dụng chung kiến trúc `MedSamLoRA` (LoRA r=8, α=16 trên 12 tầng Q/V Image Encoder + mở khóa Mask Decoder),
hàm mất mát `SegmentationLoss` (`0.5 * L_Dice + 0.5 * L_Focal/BCE`) và `Box Jittering ±10px` (hệ 1024) của `dev`.

Ví dụ sử dụng trên Google Colab / Linux:
    python -m engine.train_medsam_lora_bao \
        --ann dataset/brats2020_annotations.json \
        --medsam-ckpt checkpoints/medsam_vit_b.pth \
        --epochs 5 --batch-size 4 --grad-accum 4 --eval-batch-size 4 --amp \
        --eval-split test --out /content/drive/MyDrive/BrainTumorDetect/week4_medsam_lora_brats
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint as grad_checkpoint_fn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from data.skull_crop import binarize_mask, read_image  # noqa: E402
from data.unified_dataset import UnifiedBrainMRIDataset  # noqa: E402
from engine._common import (  # noqa: E402
    make_worker_init_fn,
    safe_torch_load,
    save_json_atomic,
    save_torch_atomic,
    seed_everything,
    validate_device,
)
from models.medsam_lora import MedSamLoRA, jitter_boxes  # noqa: E402
from utils.checkpoints import CHECKPOINTS, checkpoint_path, md5sum  # noqa: E402
from utils.losses import SegmentationLoss  # noqa: E402
from utils.metrics import dice_score, hd95, iou_score  # noqa: E402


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


def batch_dice_iou_torch(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tính chính xác Dice và IoU nhị phân ngay trên thiết bị hiện tại (tránh đồng bộ GPU->CPU mỗi bước)."""
    if not (0.0 < threshold < 1.0):
        pred = torch.sigmoid(logits.float()) > threshold
    else:
        logit_thr = math.log(threshold / (1.0 - threshold))
        pred = logits.float() > logit_thr
    gt = targets > 0
    if pred.ndim == 4 and pred.shape[1] == 1:
        pred = pred[:, 0]
    if gt.ndim == 4 and gt.shape[1] == 1:
        gt = gt[:, 0]

    p_flat = pred.reshape(pred.shape[0], -1)
    g_flat = gt.reshape(gt.shape[0], -1)
    p_sum = p_flat.sum(dim=1).float()
    g_sum = g_flat.sum(dim=1).float()
    inter = (p_flat & g_flat).sum(dim=1).float()
    denom_d = p_sum + g_sum
    denom_i = p_sum + g_sum - inter
    both_empty = denom_d == 0

    dice = torch.where(both_empty, torch.ones_like(denom_d), (2.0 * inter) / denom_d.clamp(min=1.0))
    iou = torch.where(both_empty, torch.ones_like(denom_i), inter / denom_i.clamp(min=1.0))
    return dice, iou, (p_sum == 0), (g_sum == 0)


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
    ds = UnifiedBrainMRIDataset(
        ann_files, train=train, datasets=ds_filter, split=split, root=root, return_224=False
    )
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
    if verify and md5sum(path) != CHECKPOINTS["medsam"]["md5"]:
        raise RuntimeError(f"MD5 của {path.name} không khớp bản chuẩn MedSAM.")
    sam.load_state_dict(safe_torch_load(path, map_location="cpu", allow_unsafe_fallback=False))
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
    log_every: int = 100,
) -> dict:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    grad_accum = max(int(grad_accum), 1)
    loss_sum, dice_loss_sum, pixel_loss_sum, dice_sum, n = 0.0, 0.0, 0.0, 0.0, 0
    accum_steps = 0
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    t0 = time.time()

    def _optimizer_step() -> None:
        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(optimizer)
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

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

        remaining = len(loader) - step + 1
        window = grad_accum if (accum_steps + remaining) >= grad_accum else max(accum_steps + remaining, 1)
        with torch.amp.autocast("cuda", enabled=amp and device.startswith("cuda")):
            logits = forward_sam_boxes(
                model.sam, img, boxes, grad_checkpoint=grad_checkpoint, training_mode=True
            )
            loss_dict = criterion(logits[:, 0], gt_mask)
            loss = loss_dict["loss"] / float(window)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()

        accum_steps += 1
        if accum_steps >= grad_accum:
            _optimizer_step()
            accum_steps = 0

        bsz = int(img.shape[0])
        loss_sum += float(loss_dict["loss"].item()) * bsz
        dice_loss_sum += float(loss_dict["dice_loss"].item()) * bsz
        pixel_loss_sum += float(loss_dict["pixel_loss"].item()) * bsz
        with torch.no_grad():
            d_batch, _, _, _ = batch_dice_iou_torch(logits[:, 0], gt_mask, threshold=threshold)
            dice_sum += float(d_batch.sum().item())
        n += bsz

        if log_every > 0 and (step % log_every == 0 or step == len(loader)):
            print(
                f"  [Train] step {step}/{len(loader)} | loss={loss_sum / max(n, 1):.4f} "
                f"| dice={dice_sum / max(n, 1):.4f} | {time.time() - t0:.1f}s",
                flush=True,
            )

    if accum_steps > 0:
        _optimizer_step()

    return {
        "loss": loss_sum / max(n, 1),
        "dice_loss": dice_loss_sum / max(n, 1),
        "pixel_loss": pixel_loss_sum / max(n, 1),
        "dice": dice_sum / max(n, 1),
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

    with torch.inference_mode():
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

            if compute_hd95:
                preds = (torch.sigmoid(logits[:, 0].float()) > threshold).cpu().numpy()
                gts = (gt_mask > 0).cpu().numpy()
                for local_i, orig_i in enumerate(kept_positions):
                    p, g = preds[local_i], gts[local_i]
                    rows.append(
                        {
                            "sample_idx": int(sample_indices[orig_i]),
                            "case_id": str(case_ids[orig_i]),
                            "slice": int(slice_ids[orig_i]),
                            "img_path": str(img_paths[orig_i]),
                            "dice": float(dice_score(p, g)),
                            "iou": float(iou_score(p, g)),
                            "hd95": float(fast_exact_hd95(p, g, spacing=1.0)),
                            "pred_empty": int(not p.any()),
                            "gt_empty": int(not g.any()),
                        }
                    )
            else:
                d_b, i_b, p_emp, g_emp = batch_dice_iou_torch(logits[:, 0], gt_mask, threshold=threshold)
                d_list = d_b.cpu().tolist()
                i_list = i_b.cpu().tolist()
                pe_list = p_emp.cpu().tolist()
                ge_list = g_emp.cpu().tolist()
                for local_i, orig_i in enumerate(kept_positions):
                    rows.append(
                        {
                            "sample_idx": int(sample_indices[orig_i]),
                            "case_id": str(case_ids[orig_i]),
                            "slice": int(slice_ids[orig_i]),
                            "img_path": str(img_paths[orig_i]),
                            "dice": float(d_list[local_i]),
                            "iou": float(i_list[local_i]),
                            "hd95": float("nan"),
                            "pred_empty": int(pe_list[local_i]),
                            "gt_empty": int(ge_list[local_i]),
                        }
                    )

            n += int(img.shape[0])
            if log_every > 0 and (step % log_every == 0 or step == len(loader)):
                print(f"  [Eval] step {step}/{len(loader)} | samples={n} | {time.time() - t0:.1f}s", flush=True)

    summary = summarize_per_sample_rows(rows)
    summary["loss"] = loss_sum / max(n, 1) if criterion is not None else float("nan")
    summary["per_sample"] = rows
    return summary


def _save_csv_atomic(rows: list[dict], path: Path, fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = fieldnames if fieldnames is not None else list(rows[0].keys())
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def save_per_sample_csv(rows: list[dict], path: Path) -> None:
    fieldnames = ["sample_idx", "case_id", "slice", "img_path", "dice", "iou", "hd95", "pred_empty", "gt_empty"]
    _save_csv_atomic(rows, path, fieldnames=fieldnames)


def load_per_sample_csv(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", newline="", encoding="utf-8-sig") as f:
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


def _cache_matches_dataset(rows: list[dict], eval_ds: IndexedSegDataset) -> bool:
    if len(rows) != len(eval_ds):
        return False
    for row, rec in zip(rows, eval_ds.records):
        if str(row.get("img_path", "")) != str(rec.get("img_path", "")):
            return False
    return True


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
    except ValueError:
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

    _save_csv_atomic(paired_rows, out_dir / "per_image_comparison.csv")

    case_rows = []
    for case_id in sorted(by_case.keys()):
        items = by_case[case_id]
        zs_d = float(np.mean([x["zs_dice"] for x in items]))
        lr_d = float(np.mean([x["lora_dice"] for x in items]))
        zs_i = float(np.mean([x["zs_iou"] for x in items]))
        lr_i = float(np.mean([x["lora_iou"] for x in items]))
        # Pair HD95 strictly on mutually-finite slices within each case so delta_hd95 is truly paired
        paired_h = [
            (x["zs_hd95"], x["lora_hd95"])
            for x in items
            if not np.isnan(x["zs_hd95"]) and not np.isnan(x["lora_hd95"])
        ]
        zs_h = float(np.mean([p[0] for p in paired_h])) if paired_h else float("nan")
        lr_h = float(np.mean([p[1] for p in paired_h])) if paired_h else float("nan")
        case_rows.append(
            {
                "case_id": case_id,
                "n_slices": len(items),
                "n_hd95_paired_slices": len(paired_h),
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

    _save_csv_atomic(case_rows, out_dir / "per_case_comparison.csv")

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

    save_json_atomic(out_dir / "comparison_week2_vs_week4.json", comp)
    plot_week4_comparison(case_rows, comp, out_dir / "week4_dice_hd95_comparison.png")
    return comp


def save_qualitative_comparison_grid(
    lora_sam: torch.nn.Module,
    zs_sam: torch.nn.Module,
    eval_ds: IndexedSegDataset,
    paired_csv: Path,
    out_path: Path,
    device: str,
    amp: bool = False,
    threshold: float = 0.5,
    n_samples: int = 4,
) -> None:
    """Xuất lưới định tính 4 mẫu đại diện trên tập test: MRI gốc | GT Mask | Zero-shot (Tuần 2) | MedSAM-LoRA (Tuần 4)."""
    if not paired_csv.exists():
        return
    with open(paired_csv, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    valid_rows = [r for r in rows if not math.isnan(float(r["zs_hd95"])) and not math.isnan(float(r["lora_hd95"]))]
    pool = valid_rows if len(valid_rows) >= n_samples else rows
    pool_sorted = sorted(pool, key=lambda r: float(r["delta_dice"]), reverse=True)
    if len(pool_sorted) <= n_samples:
        chosen = pool_sorted
    else:
        picks = [0, max(1, len(pool_sorted) // 4), len(pool_sorted) // 2, len(pool_sorted) - 1]
        seen, chosen = set(), []
        for idx_p in picks:
            sid = int(pool_sorted[idx_p]["sample_idx"])
            if sid not in seen:
                seen.add(sid)
                chosen.append(pool_sorted[idx_p])

    def _overlay(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
        out = rgb.astype(np.float32).copy()
        m = mask > 0
        if m.any():
            out[m] = 0.55 * out[m] + 0.45 * np.asarray(color, dtype=np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)

    lora_sam.eval()
    zs_sam.eval()
    n_rows = len(chosen)
    fig, axes = plt.subplots(n_rows, 4, figsize=(15, 3.6 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    # Sequential model placement avoids holding 2x ViT-B SAM instances on GPU simultaneously.
    cached_items = [eval_ds[int(row["sample_idx"])] for row in chosen]
    zs_masks: list[np.ndarray] = []
    lr_masks: list[np.ndarray] = []

    with torch.inference_mode():
        zs_sam.to(device)
        for item in cached_items:
            img_t = item["image_1024"].unsqueeze(0).to(device)
            box_t = item["gt_box"].unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=amp and device.startswith("cuda")):
                zs_lg = forward_sam_boxes(zs_sam, img_t, box_t, grad_checkpoint=False, training_mode=False)
            zs_masks.append((torch.sigmoid(zs_lg[0, 0].float()) > threshold).cpu().numpy())
        if device.startswith("cuda"):
            zs_sam.to("cpu")
            torch.cuda.empty_cache()

        lora_sam.to(device)
        for item in cached_items:
            img_t = item["image_1024"].unsqueeze(0).to(device)
            box_t = item["gt_box"].unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=amp and device.startswith("cuda")):
                lr_lg = forward_sam_boxes(lora_sam, img_t, box_t, grad_checkpoint=False, training_mode=False)
            lr_masks.append((torch.sigmoid(lr_lg[0, 0].float()) > threshold).cpu().numpy())

        for r_i, (row, item, zs_m, lr_m) in enumerate(zip(chosen, cached_items, zs_masks, lr_masks)):
            gt_np = (item["gt_mask"].numpy() > 0)

            rgb = (item["image_1024"].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            rgb_s = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
            gt_s = cv2.resize(gt_np.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
            zs_s = cv2.resize(zs_m.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
            lr_s = cv2.resize(lr_m.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0

            bx = (item["gt_box"].numpy() / 4.0).astype(float)
            axes[r_i, 0].imshow(rgb_s)
            axes[r_i, 0].add_patch(plt.Rectangle((bx[0], bx[1]), bx[2] - bx[0], bx[3] - bx[1], fill=False, edgecolor="#FACC15", lw=1.6))
            axes[r_i, 0].set_title(f"{row['case_id']} (z={row['slice']})")

            axes[r_i, 1].imshow(_overlay(rgb_s, gt_s, (34, 197, 94)))
            axes[r_i, 1].set_title("Ground Truth")

            axes[r_i, 2].imshow(_overlay(rgb_s, zs_s, (59, 130, 246)))
            axes[r_i, 2].set_title(f"Zero-shot (Tuần 2)\nDice={float(row['zs_dice'])*100:.1f}% | HD95={float(row['zs_hd95']):.1f}px")

            axes[r_i, 3].imshow(_overlay(rgb_s, lr_s, (239, 68, 68)))
            axes[r_i, 3].set_title(f"MedSAM-LoRA (Tuần 4)\nDice={float(row['lora_dice'])*100:.1f}% | HD95={float(row['lora_hd95']):.1f}px")

            for c_i in range(4):
                axes[r_i, c_i].axis("off")

    plt.suptitle("So sánh định tính BraTS2020: MedSAM Zero-shot (Tuần 2) vs MedSAM-LoRA (Tuần 4)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def render_week4_bao_report(
    comp: dict,
    history: list[dict],
    args_dict: dict,
    out_path: Path,
    param_counts: dict | None = None,
    split_counts: dict | None = None,
) -> None:
    """Tự động sinh file BAO_CAO_TUAN4.md hoàn chỉnh trực tiếp từ số liệu thực nghiệm JSON/CSV."""
    cs = comp["case_level"]
    sl = comp["slice_level"]
    n_cases = comp["n_cases"]
    n_slices = comp["n_slices"]
    n_boot = comp.get("n_bootstrap", 5000)

    if history:
        best_row = max(history, key=lambda h: float(h.get("val_dice", -1.0)))
        train_line = (
            f"Huấn luyện `{len(history)}` epoch (tối ưu tại epoch `{int(best_row['epoch'])}`, "
            f"`val_dice = {float(best_row['val_dice']) * 100:.2f}%`, `val_iou = {float(best_row['val_iou']) * 100:.2f}%`)."
        )
    else:
        train_line = "Đánh giá trực tiếp từ checkpoint `best_medsam_lora.pt`."

    def _pct(v: float) -> str:
        return f"{v * 100:.2f}%"

    def _dpct(v: float) -> str:
        return f"{v * 100:+.2f}%"

    pc = param_counts or {}
    lora_p = int(pc.get("lora_params", 294_912))
    dec_p = int(pc.get("mask_decoder_params", 4_058_340))
    tr_p = int(pc.get("trainable", lora_p + dec_p))
    tot_p = int(pc.get("total", 94_030_384))
    enc_p = int(pc.get("image_encoder_frozen_params", 89_670_912))
    tr_pct = 100.0 * tr_p / max(tot_p, 1)

    sc = split_counts or {}
    tr_desc = f"`{sc['train_slices']:,}` lát (`{sc['train_cases']}` ca) Train" if "train_slices" in sc else "`16.128` lát (`259` ca) Train"
    va_desc = f"`{sc['val_slices']:,}` lát (`{sc['val_cases']}` ca) Validation" if "val_slices" in sc else "`3.313` lát (`55` ca) Validation"
    lora_r_val = args_dict.get("lora_r", 8)
    lora_a_val = args_dict.get("lora_alpha", 16)

    md = f"""# BÁO CÁO THỰC NGHIỆM TUẦN 4 — Lâm Gia Bảo (Dataset 4: BraTS2020)

**Nhiệm vụ Tuần 4:**
1. Huấn luyện và kiểm thử **`MedSAM-LoRA (r = {lora_r_val}, α = {lora_a_val})`** trên **Dataset 4 (BraTS2020)** với lát cắt đa xung `[FLAIR, T1ce, T2]`.
2. Đo mức cải thiện chỉ số phân vùng **`Dice`** và sai số biên **`HD95`** trên cùng tập kiểm thử BraTS2020 so với mốc **MedSAM Zero-shot ở Tuần 2**.

---

## 1. Kiến trúc & Cấu hình Huấn luyện (`engine/train_medsam_lora_bao.py`)
- **Dữ liệu phân vùng BraTS2020 (`BraTS20_Training_XXX`, `has_tumor = 1, has_mask = True`):** {tr_desc} / {va_desc} / `{n_slices}` lát (`{n_cases}` ca) Test.
- **Kiến trúc `MedSamLoRA` (`models/medsam_lora.py`):** Đóng băng `Image Encoder (ViT-B, {enc_p:,} tham số)` và `Prompt Encoder`; chèn LoRA (`r = {lora_r_val}`, `α = {lora_a_val}`, `dropout = {args_dict.get('lora_dropout', 0.05)}`, `{lora_p:,}` tham số) vào `Query` và `Value` của 12 khối Attention; mở khóa `Mask Decoder` (`{dec_p:,}` tham số) → tổng khả huấn **`{tr_p:,} / {tot_p:,}` (`{tr_pct:.2f}%`)**.
- **Hàm mất mát & tối ưu:** $L_{{\\text{{Seg}}}} = 0.5\\,L_{{\\text{{Dice}}}} + 0.5\\,L_{{\\text{{Focal}}}}$ + **`Box Jittering ±{args_dict.get('box_jitter', 10.0):.0f}px`** (hệ `1024×1024`), `AdamW` (`lr = {args_dict.get('lr_lora', 1e-4)}`), `CosineAnnealingLR`, `AMP FP16`. {train_line}
- **Giao thức đánh giá đối sánh công bằng:** Cả `MedSAM Zero-shot (Tuần 2)` và `MedSAM-LoRA (Tuần 4)` dùng chung chuẩn hóa min-max `[0, 1]`, nội suy logit `256×256 → 1024×1024` trước sigmoid (`threshold = {args_dict.get('threshold', 0.5)}`), và đánh giá ghép cặp trên đúng `{n_cases}` ca (`{n_slices}` lát) tập `test`.

---

## 2. Đối sánh Dice & HD95: MedSAM Zero-shot (Tuần 2) vs MedSAM-LoRA (Tuần 4)

### 2.1. Mốc tham chiếu Tuần 2 (`reports/tuan2/week2/README.md`)
- Trên tập `val` BraTS2020 (`3.313` lát, `55` ca) ở Tuần 2: **MedSAM Zero-shot** đạt `Dice = 78.80%` (TB lát) / `78.22%` (TB theo ca); `IoU = 67.80%` (TB lát) / `67.03%` (TB theo ca).
- Vì Tuần 2 chưa đo `HD95` và chưa đánh giá trên tập `test`, bảng dưới đây đối chiếu trực tiếp hai mô hình trên cùng tập `test` (`{n_cases}` ca / `{n_slices}` lát), với suy luận thống kê chính ở mức **ca bệnh (`case_level`)** bằng **Bootstrap 95% CI (`{n_boot}` lần theo ca)** và **kiểm định Wilcoxon ghép cặp theo ca**.

### 2.2. Kết quả trên Tập `test` BraTS2020 — Mức Ca bệnh (`n = {n_cases}` ca, suy luận chính)

| Phương pháp (Oracle Box) | Mask Dice TB ± SD | Mask IoU TB ± SD | HD95 ↓ (px @1024) | Win Rate (theo ca) |
|---|---:|---:|---:|---:|
| **MedSAM Zero-shot (Tuần 2)** | {_pct(cs['dice']['zeroshot_mean'])} ± {_pct(cs['dice']['zeroshot_sd'])} | {_pct(cs['iou']['zeroshot_mean'])} ± {_pct(cs['iou']['zeroshot_sd'])} | {cs['hd95']['zeroshot_mean']:.2f} ± {cs['hd95']['zeroshot_sd']:.2f} | — |
| **MedSAM-LoRA (Tuần 4)** | **{_pct(cs['dice']['lora_mean'])} ± {_pct(cs['dice']['lora_sd'])}** | **{_pct(cs['iou']['lora_mean'])} ± {_pct(cs['iou']['lora_sd'])}** | **{cs['hd95']['lora_mean']:.2f} ± {cs['hd95']['lora_sd']:.2f}** | **{_pct(cs['dice']['win_rate'])} (Dice) / {_pct(cs['hd95']['win_rate'])} (HD95)** |
| **Cải thiện ($\Delta$, CI 95%, Wilcoxon $p$)** | **{_dpct(cs['dice']['delta_mean'])}** (`[{_dpct(cs['dice']['ci95_low'])}, {_dpct(cs['dice']['ci95_high'])}]`, $p = {cs['dice']['wilcoxon_p']:.2e}$) | **{_dpct(cs['iou']['delta_mean'])}** (`[{_dpct(cs['iou']['ci95_low'])}, {_dpct(cs['iou']['ci95_high'])}]`, $p = {cs['iou']['wilcoxon_p']:.2e}$) | **{cs['hd95']['delta_mean']:+.2f} px** (`[{cs['hd95']['ci95_low']:+.2f}, {cs['hd95']['ci95_high']:+.2f}]`, $p = {cs['hd95']['wilcoxon_p']:.2e}$) | — |

### 2.3. Kết quả trên Tập `test` BraTS2020 — Mức Lát cắt (`n = {n_slices}` lát)

| Phương pháp (Oracle Box) | Mask Dice TB ± SD | Mask IoU TB ± SD | HD95 ↓ (px @1024) |
|---|---:|---:|---:|
| **MedSAM Zero-shot (Tuần 2)** | {_pct(sl['dice']['zeroshot_mean'])} ± {_pct(sl['dice']['zeroshot_sd'])} | {_pct(sl['iou']['zeroshot_mean'])} ± {_pct(sl['iou']['zeroshot_sd'])} | {sl['hd95']['zeroshot_mean']:.2f} ± {sl['hd95']['zeroshot_sd']:.2f} |
| **MedSAM-LoRA (Tuần 4)** | **{_pct(sl['dice']['lora_mean'])} ± {_pct(sl['dice']['lora_sd'])}** | **{_pct(sl['iou']['lora_mean'])} ± {_pct(sl['iou']['lora_sd'])}** | **{sl['hd95']['lora_mean']:.2f} ± {sl['hd95']['lora_sd']:.2f}** |
| **Cải thiện ($\Delta$)** | **{_dpct(sl['dice']['delta_mean'])}** | **{_dpct(sl['iou']['delta_mean'])}** | **{sl['hd95']['delta_mean']:+.2f} px** |

---

## 3. Biểu đồ & Minh họa Trực quan
- ![Đường cong huấn luyện](../../../image/tuan4/bao/training_curves.png)
- ![Đối sánh Dice & HD95 theo ca bệnh](../../../image/tuan4/bao/week4_dice_hd95_comparison.png)
- ![So sánh định tính BraTS2020](../../../image/tuan4/bao/week4_qualitative_brats_grid.png)

## 4. Tài liệu & Dữ liệu Kiểm chứng
- Bảng số liệu: [comparison_week2_vs_week4.csv](comparison_week2_vs_week4.csv), [comparison_week2_vs_week4.json](comparison_week2_vs_week4.json), [per_case_comparison.csv](per_case_comparison.csv), [history.csv](history.csv).
- Notebook Colab tái lập: [Week4_MedSAM_LoRA_BraTS2020_Bao_Colab.ipynb](../../../notebooks/Week4_MedSAM_LoRA_BraTS2020_Bao_Colab.ipynb).
- Checkpoint (`best_medsam_lora.pt`, `latest_medsam_lora.pt`): lưu trữ nội bộ nhóm trên Google Drive (không đưa lên Git).
"""
    out_path.write_text(md, encoding="utf-8")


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
    if zs_hd and lr_hd:
        bp2 = axes[1].boxplot([zs_hd, lr_hd], patch_artist=True, widths=0.45)
        axes[1].set_xticklabels(["MedSAM Zero-shot\n(Tuần 2)", "MedSAM-LoRA\n(Tuần 4)"])
        for patch, color in zip(bp2["boxes"], ["#94A3B8", "#1B365D"]):
            patch.set_facecolor(color)
    else:
        axes[1].text(0.5, 0.5, "Không có mẫu HD95 hữu hạn", ha="center", va="center", transform=axes[1].transAxes)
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


def _save_history_and_curves(history: list[dict], out_dir: Path) -> None:
    if not history:
        return
    _save_csv_atomic(history, out_dir / "history.csv")
    plot_training_curves(history, out_dir / "training_curves.png")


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

    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lr-decoder", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=3)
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
    validate_device(args.device)
    if args.epochs < 1 or args.batch_size < 1 or args.eval_batch_size < 1 or args.grad_accum < 1:
        ap.error("--epochs, --batch-size, --eval-batch-size, --grad-accum phải >= 1.")

    seed_everything(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json_atomic(out_dir / "config.json", vars(args))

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
    p_counts = model.param_counts()
    print("Thông số MedSAM-LoRA:", json.dumps(p_counts, ensure_ascii=False))

    if args.resume_weights:
        model.load_checkpoint(args.resume_weights, map_location=args.device)
        print(f"Đã nạp trọng số từ {args.resume_weights}")
    elif args.eval_only:
        default_best = out_dir / "best_medsam_lora.pt"
        if not default_best.exists():
            raise FileNotFoundError(
                f"Chế độ --eval-only yêu cầu --resume-weights hoặc checkpoint đã huấn luyện tại {default_best}."
            )
        model.load_checkpoint(default_best, map_location=args.device)
        print(f"Đã tự động nạp trọng số đánh giá từ {default_best}")

    criterion = SegmentationLoss(
        mode=args.loss_mode,
        dice_weight=args.dice_weight,
        pixel_weight=args.pixel_weight,
    )
    use_grad_ckpt = not args.no_grad_checkpoint
    history: list[dict] = []
    split_counts: dict[str, int] = {}

    if not args.eval_only:
        train_ds = build_tumor_dataset(args.ann, args.datasets, "train", train=True, limit=args.limit, seed=args.seed, root=args.root)
        val_ds = build_tumor_dataset(args.ann, args.datasets, "val", train=False, limit=args.limit, seed=args.seed, root=args.root)
        split_counts = {
            "train_slices": len(train_ds),
            "train_cases": len({extract_case_id(r) for r in train_ds.records}),
            "val_slices": len(val_ds),
            "val_cases": len({extract_case_id(r) for r in val_ds.records}),
        }
        print(f"Dữ liệu BraTS2020 có u: train={len(train_ds)} | val={len(val_ds)}")

        pin = args.device.startswith("cuda")
        w_init = make_worker_init_fn(args.seed)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=pin, worker_init_fn=w_init)
        val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin, worker_init_fn=w_init)

        optimizer = torch.optim.AdamW(
            model.param_groups(lr_lora=args.lr_lora, lr_decoder=args.lr_decoder, weight_decay=args.weight_decay)
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp and args.device.startswith("cuda"))

        start_ep = 1
        best_dice = -1.0
        patience_cnt = 0

        ckpt_file = out_dir / "training_checkpoint.pt"
        if ckpt_file.exists():
            state = safe_torch_load(ckpt_file, map_location=args.device, allow_unsafe_fallback=True)
            model.load_state_dict(state["model_trainable"], strict=False)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scheduler.T_max = max(args.epochs, int(state["epoch"]) + 1)
            if state.get("scaler") is not None and scaler.is_enabled():
                scaler.load_state_dict(state["scaler"])
            start_ep = int(state["epoch"]) + 1
            best_dice = float(state["best_dice"])
            patience_cnt = int(state["patience_cnt"])
            history = list(state.get("history", []))
            _save_history_and_curves(history, out_dir)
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
            save_torch_atomic(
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
            _save_history_and_curves(history, out_dir)

            print(
                f"Epoch {ep:3d}/{args.epochs} | train_loss={tr['loss']:.4f} dice={tr['dice']:.4f} | "
                f"val_loss={va['loss']:.4f} dice={val_dice:.4f} iou={val_iou:.4f} | {row['seconds']}s{star}",
                flush=True,
            )
            if args.patience > 0 and patience_cnt >= args.patience:
                print(f"Early Stopping tại epoch {ep} (không cải thiện {args.patience} epochs).")
                break

        best_ckpt = out_dir / "best_medsam_lora.pt"
        if best_ckpt.exists():
            model.load_checkpoint(best_ckpt, map_location=args.device)
    else:
        hist_csv = out_dir / "history.csv"
        if hist_csv.exists():
            with open(hist_csv, "r", newline="", encoding="utf-8-sig") as f:
                history = list(csv.DictReader(f))
        elif (out_dir / "training_checkpoint.pt").exists():
            state = safe_torch_load(out_dir / "training_checkpoint.pt", map_location="cpu", allow_unsafe_fallback=True)
            history = list(state.get("history", []))
            _save_history_and_curves(history, out_dir)

    eval_ds = build_tumor_dataset(
        args.ann, args.datasets, args.eval_split, train=False, limit=args.limit, seed=args.seed, root=args.root
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
        worker_init_fn=make_worker_init_fn(args.seed),
    )

    lora_cache = out_dir / f"medsam_lora_{args.eval_split}_per_sample.csv"
    lora_rows: list[dict] | None = None
    if lora_cache.exists() and not args.overwrite_eval:
        cand_rows = load_per_sample_csv(lora_cache)
        if _cache_matches_dataset(cand_rows, eval_ds):
            lora_rows = cand_rows
            lora_res = summarize_per_sample_rows(lora_rows)
            print(f"\nNạp cache đánh giá MedSAM-LoRA từ {lora_cache} (n={len(lora_rows)}).")
        else:
            print(f"\n[Warn] Cache {lora_cache} không khớp tập eval hiện tại (n={len(cand_rows)} vs {len(eval_ds)}), chạy lại.")
    if lora_rows is None:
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
    save_json_atomic(out_dir / f"medsam_lora_{args.eval_split}_metrics.json", lora_res)

    if not args.skip_zeroshot:
        if args.device.startswith("cuda"):
            model.to("cpu")
            torch.cuda.empty_cache()

        zs_sam = None
        zs_cache = out_dir / f"medsam_zeroshot_{args.eval_split}_per_sample.csv"
        zs_rows: list[dict] | None = None
        if zs_cache.exists() and not args.overwrite_eval:
            cand_zs = load_per_sample_csv(zs_cache)
            if _cache_matches_dataset(cand_zs, eval_ds):
                zs_rows = cand_zs
                zs_res = summarize_per_sample_rows(zs_rows)
                print(f"Nạp cache đánh giá MedSAM Zero-shot từ {zs_cache} (n={len(zs_rows)}).")
            else:
                print(f"[Warn] Cache {zs_cache} không khớp tập eval hiện tại (n={len(cand_zs)} vs {len(eval_ds)}), chạy lại.")
        if zs_rows is None:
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
            if args.device.startswith("cuda"):
                zs_sam.to("cpu")
                torch.cuda.empty_cache()

        print(
            f"  MedSAM Zero-shot (Tuần 2): Dice={zs_res['dice']['mean']:.4f}±{zs_res['dice']['sd']:.4f} | "
            f"IoU={zs_res['iou']['mean']:.4f} | HD95={zs_res['hd95']['mean']:.2f}px (undef={zs_res['hd95_n_undefined']})"
        )
        save_json_atomic(out_dir / f"medsam_zeroshot_{args.eval_split}_metrics.json", zs_res)

        comp = compare_week2_vs_week4(zs_rows, lora_rows, out_dir, n_boot=args.n_boot, seed=args.seed)
        if zs_sam is None:
            zs_sam = load_zeroshot_sam(
                medsam_ckpt=args.medsam_ckpt,
                ckpt_dir=args.ckpt_dir,
                pretrained=not args.no_pretrained,
                verify=not args.no_verify,
            )
        save_qualitative_comparison_grid(
            lora_sam=model.sam,
            zs_sam=zs_sam,
            eval_ds=eval_ds,
            paired_csv=out_dir / "per_image_comparison.csv",
            out_path=out_dir / "week4_qualitative_brats_grid.png",
            device=args.device,
            amp=args.amp,
            threshold=args.threshold,
        )
        render_week4_bao_report(
            comp,
            history,
            vars(args),
            out_dir / "BAO_CAO_TUAN4.md",
            param_counts=p_counts,
            split_counts=split_counts or None,
        )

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
