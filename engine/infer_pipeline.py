"""CLI suy luận End-to-End & Benchmark tối ưu (FP16, Early Exit, Image Embedding Caching, Hậu xử lý hình thái học).

Ví dụ sử dụng trên Google Colab / Linux:
    # 1. Suy luận trực quan trên 1 ảnh MRI
    python -m engine.infer_pipeline \
        --vit-ckpt /content/drive/MyDrive/BrainTumorDetect/checkpoints/best_lora.pt \
        --medsam-ckpt /content/BrainTumorDetect/checkpoints/medsam_vit_b.pth \
        --medsam-lora-ckpt /content/drive/MyDrive/BrainTumorDetect/checkpoints/best_medsam_lora.pt \
        --image /content/BrainTumorDetect/dataset/brisc2025_png/images/sample.png \
        --out /content/drive/MyDrive/BrainTumorDetect/week5_pipeline/single

    # 2. Đánh giá End-to-End + Benchmark FP32 vs FP16 vs Early Exit vs Image Embedding Cache
    # (Lưu ý: các tập --ann đã qua chuẩn hóa Tuần 1 sẽ tự động tắt skull-crop & CLAHE trừ khi bật --force-skull-crop/--force-clahe)
    python -m engine.infer_pipeline \
        --vit-ckpt /content/drive/MyDrive/BrainTumorDetect/checkpoints/best_lora.pt \
        --medsam-ckpt /content/BrainTumorDetect/checkpoints/medsam_vit_b.pth \
        --medsam-lora-ckpt /content/drive/MyDrive/BrainTumorDetect/checkpoints/best_medsam_lora.pt \
        --ann dataset/ds3_annotations.json --split test --limit 100 --benchmark \
        --out /content/drive/MyDrive/BrainTumorDetect/week5_pipeline/benchmark
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from data.skull_crop import binarize_mask, read_image  # noqa: E402
from engine._common import save_json_atomic, validate_device  # noqa: E402
from models.cascaded_pipeline import BrainTumorCascadedPipeline, PipelineConfig, PipelineResult  # noqa: E402
from utils.metrics import dice_score, hd95, iou_score  # noqa: E402
from utils.postprocess import PostProcessConfig  # noqa: E402


def _make_overlay(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int] = (239, 68, 68), alpha: float = 0.45) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    m = np.asarray(mask) > 0
    if m.any():
        col = np.asarray(color, dtype=np.float32)
        out[m] = (1.0 - alpha) * out[m] + alpha * col
    return np.clip(out, 0, 255).astype(np.uint8)


def save_pipeline_visual(
    rgb: np.ndarray,
    result: PipelineResult,
    out_path: Path,
    gt_mask: np.ndarray | None = None,
    title_prefix: str = "",
) -> None:
    """Lưu ảnh trực quan 5 cột: MRI gốc -> Cắt sọ+CLAHE -> Hybrid Prompt -> Raw Mask -> Hậu xử lý Overlay."""
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2))
    x0, y0, x1, y1 = result.crop_box

    axes[0].imshow(rgb)
    rect_crop = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#38BDF8", linewidth=1.8, linestyle="--")
    axes[0].add_patch(rect_crop)
    axes[0].set_title("1. MRI gốc + Khung cắt sọ")

    cropped = result.cropped_rgb if result.cropped_rgb is not None else rgb[y0:y1, x0:x1]
    axes[1].imshow(cropped)
    axes[1].set_title(f"2. Cắt sọ + CLAHE\nP(Tumor)={result.tumor_prob:.3f}")

    axes[2].imshow(rgb)
    if result.early_exit:
        axes[2].set_title("3. Ngắt sớm (Early Exit)\nNo Tumor — Bỏ qua MedSAM")
    else:
        if result.box_orig is not None:
            bx0, by0, bx1, by1 = result.box_orig
            axes[2].add_patch(plt.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, edgecolor="#22C55E", linewidth=2.0))
        if result.point_coords_orig is not None and result.point_labels is not None:
            for (px, py), lbl in zip(result.point_coords_orig, result.point_labels):
                c = "#FACC15" if int(lbl) == 1 else "#EF4444"
                marker = "*" if int(lbl) == 1 else "x"
                axes[2].scatter([px], [py], c=c, marker=marker, s=110, linewidths=1.5)
        axes[2].set_title(f"3. Hybrid Prompt ({result.prompt_mode_used})\nLớp: {result.pred_label}")

    raw_ov = _make_overlay(rgb, result.raw_mask_orig, color=(59, 130, 246), alpha=0.45)
    axes[3].imshow(raw_ov)
    axes[3].set_title(f"4. MedSAM-LoRA Raw\n({int(result.raw_mask_orig.sum())} px)")

    post_ov = _make_overlay(rgb, result.final_mask_orig, color=(239, 68, 68), alpha=0.45)
    if gt_mask is not None and gt_mask.any():
        contours, _ = cv2.findContours(gt_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(post_ov, contours, -1, (34, 197, 94), 2)
    axes[4].imshow(post_ov)
    subtitle = f"({int(result.final_mask_orig.sum())} px)"
    if gt_mask is not None and gt_mask.any():
        d_raw = dice_score(result.raw_mask_orig, gt_mask)
        d_post = dice_score(result.final_mask_orig, gt_mask)
        subtitle = f"Dice: {d_raw:.3f} → {d_post:.3f}"
    axes[4].set_title(f"5. Hậu xử lý hình thái\n{subtitle}")

    for ax in axes:
        ax.axis("off")

    status = "EARLY EXIT" if result.early_exit else ("CACHE HIT" if result.cache_hit else "FULL PIPELINE")
    fig.suptitle(
        f"{title_prefix}[{status}] {result.pred_label} | FP16={result.fp16_active} | Total={result.timings_ms.get('total', 0.0):.1f} ms",
        fontweight="bold",
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _summarize_latencies(lat_ms: list[float]) -> dict:
    arr = np.asarray(lat_ms, dtype=float)
    if arr.size == 0:
        return {"n": 0, "mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "fps": 0.0}
    mean_ms = float(arr.mean())
    return {
        "n": int(arr.size),
        "mean_ms": round(mean_ms, 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def run_benchmark(
    pipeline: BrainTumorCascadedPipeline,
    samples: list[dict],
    out_dir: Path,
    warmup: int = 3,
) -> dict:
    """Đo hiệu năng 4 cấu hình: FP32 (no cache), FP16 (no cache), FP16 + Early Exit, FP16 + Embedding Cache Hit."""
    if not samples:
        raise ValueError("Danh sách mẫu benchmark rỗng.")

    device = pipeline.device
    orig_fp16 = pipeline.config.use_fp16
    orig_cache = pipeline.config.enable_embedding_cache
    orig_cache_max = pipeline.embedding_cache.max_size
    orig_profile = pipeline.config.profile_timings

    try:
        pipeline.config.profile_timings = True

        # Warmup GPU/CPU trước khi bấm giờ
        for s in samples[: min(warmup, len(samples))]:
            pipeline.predict(s["rgb"], input_color="rgb", bypass_cache=True)

        # 1. FP32 (không cache, có Early Exit ở ngưỡng hiện tại)
        pipeline.config.use_fp16 = False
        pipeline.config.enable_embedding_cache = False
        pipeline.embedding_cache.clear()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        fp32_lat, fp32_masks = [], {}
        for idx, s in enumerate(samples):
            res = pipeline.predict(s["rgb"], input_color="rgb", image_key=s["key"], bypass_cache=True)
            fp32_lat.append(res.timings_ms["total"])
            fp32_masks[idx] = res.final_mask_orig
        fp32_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

        # 2. FP16 (không cache, có Early Exit) + đo chất lượng Raw vs Postprocess và độ lệch FP16 vs FP32
        pipeline.config.use_fp16 = True
        pipeline.config.enable_embedding_cache = False
        pipeline.embedding_cache.clear()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        fp16_all_lat, fp16_tumor_lat, fp16_notumor_lat = [], [], []
        raw_dices, post_dices, raw_ious, post_ious, raw_hds, post_hds = [], [], [], [], [], []
        fp16_vs_fp32_dice_diffs = []
        n_early_exit = 0
        tumor_samples = []

        for idx, s in enumerate(samples):
            res = pipeline.predict(s["rgb"], input_color="rgb", image_key=s["key"], bypass_cache=True)
            fp16_all_lat.append(res.timings_ms["total"])
            if res.early_exit:
                n_early_exit += 1
                fp16_notumor_lat.append(res.timings_ms["total"])
            else:
                fp16_tumor_lat.append(res.timings_ms["total"])
                tumor_samples.append((s, res))

            gt = s.get("gt_mask")
            if gt is not None and gt.any():
                d_raw = dice_score(res.raw_mask_orig, gt)
                d_post = dice_score(res.final_mask_orig, gt)
                raw_dices.append(d_raw)
                post_dices.append(d_post)
                raw_ious.append(iou_score(res.raw_mask_orig, gt))
                post_ious.append(iou_score(res.final_mask_orig, gt))
                h_raw = hd95(res.raw_mask_orig, gt)
                h_post = hd95(res.final_mask_orig, gt)
                if not np.isnan(h_raw):
                    raw_hds.append(h_raw)
                if not np.isnan(h_post):
                    post_hds.append(h_post)
                d_fp32 = dice_score(fp32_masks[idx], gt)
                fp16_vs_fp32_dice_diffs.append(abs(d_post - d_fp32))

        fp16_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

        # 3. FP16 + Image Embedding Caching (Cold miss lượt 1 -> Warm cache hit lượt 2 khi đổi prompt/padding)
        pipeline.config.use_fp16 = True
        pipeline.config.enable_embedding_cache = True
        cache_subset = tumor_samples[: min(20, len(tumor_samples))]
        pipeline.embedding_cache.max_size = max(orig_cache_max, len(cache_subset) + 4)
        pipeline.embedding_cache.clear()

        cold_lat, warm_hit_lat, warm_decode_ms = [], [], []
        for s, _ in cache_subset:
            r_cold = pipeline.predict(s["rgb"], input_color="rgb", image_key=s["key"], prompt_mode="box")
            cold_lat.append(r_cold.timings_ms["total"])
            r_warm = pipeline.predict(s["rgb"], input_color="rgb", image_key=s["key"], prompt_mode="hybrid")
            warm_hit_lat.append(r_warm.timings_ms["total"])
            warm_decode_ms.append(r_warm.timings_ms["stage2_decode"])

        cache_stats = pipeline.embedding_cache.stats()
    finally:
        # Khôi phục cấu hình ban đầu bất kể có lỗi hay không
        pipeline.config.use_fp16 = orig_fp16
        pipeline.config.enable_embedding_cache = orig_cache
        pipeline.embedding_cache.max_size = orig_cache_max
        pipeline.config.profile_timings = orig_profile

    fp32_stat = _summarize_latencies(fp32_lat)
    fp16_all_stat = _summarize_latencies(fp16_all_lat)
    fp16_tumor_stat = _summarize_latencies(fp16_tumor_lat)
    fp16_notumor_stat = _summarize_latencies(fp16_notumor_lat)
    cold_stat = _summarize_latencies(cold_lat)
    warm_stat = _summarize_latencies(warm_hit_lat)

    summary = {
        "device": str(device),
        "n_samples": len(samples),
        "early_exit_count": int(n_early_exit),
        "early_exit_rate": round(n_early_exit / max(len(samples), 1), 4),
        "fp32_no_cache": {**fp32_stat, "peak_vram_mb": round(fp32_vram_mb, 2)},
        "fp16_no_cache_all": {
            **fp16_all_stat,
            "peak_vram_mb": round(fp16_vram_mb, 2),
            "speedup_vs_fp32": round(fp32_stat["mean_ms"] / max(fp16_all_stat["mean_ms"], 1e-6), 2),
        },
        "fp16_tumor_only": fp16_tumor_stat,
        "fp16_early_exit_only": fp16_notumor_stat,
        "embedding_cache_cold": cold_stat,
        "embedding_cache_warm_hit": {
            **warm_stat,
            "mean_decode_only_ms": round(float(np.mean(warm_decode_ms)), 3) if warm_decode_ms else 0.0,
            "speedup_vs_cold": round(cold_stat["mean_ms"] / max(warm_stat["mean_ms"], 1e-6), 2) if warm_stat["mean_ms"] > 0 else 0.0,
            "cache_stats": cache_stats,
        },
        "postprocess_quality": {
            "n_with_gt_mask": len(raw_dices),
            "raw_dice_mean": round(float(np.mean(raw_dices)), 5) if raw_dices else None,
            "post_dice_mean": round(float(np.mean(post_dices)), 5) if post_dices else None,
            "delta_dice": round(float(np.mean(post_dices) - np.mean(raw_dices)), 5) if raw_dices else None,
            "raw_iou_mean": round(float(np.mean(raw_ious)), 5) if raw_ious else None,
            "post_iou_mean": round(float(np.mean(post_ious)), 5) if post_ious else None,
            "raw_hd95_mean": round(float(np.mean(raw_hds)), 3) if raw_hds else None,
            "post_hd95_mean": round(float(np.mean(post_hds)), 3) if post_hds else None,
            "delta_hd95": round(float(np.mean(post_hds) - np.mean(raw_hds)), 3) if (raw_hds and post_hds) else None,
            "fp16_vs_fp32_mean_abs_dice_diff": round(float(np.mean(fp16_vs_fp32_dice_diffs)), 6) if fp16_vs_fp32_dice_diffs else None,
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    save_json_atomic(out_dir / "benchmark_summary.json", summary)

    rows = [
        ("FP32 + Early Exit (No Cache)", fp32_stat["mean_ms"], fp32_stat["median_ms"], fp32_stat["fps"], 1.0, fp32_vram_mb),
        ("FP16 + Early Exit (No Cache)", fp16_all_stat["mean_ms"], fp16_all_stat["median_ms"], fp16_all_stat["fps"], summary["fp16_no_cache_all"]["speedup_vs_fp32"], fp16_vram_mb),
        ("FP16 Tumor (Cold Miss)", cold_stat["mean_ms"], cold_stat["median_ms"], cold_stat["fps"], round(fp32_stat["mean_ms"] / max(cold_stat["mean_ms"], 1e-6), 2) if cold_stat["mean_ms"] > 0 else 0.0, fp16_vram_mb),
        ("FP16 + Embedding Cache Hit", warm_stat["mean_ms"], warm_stat["median_ms"], warm_stat["fps"], round(fp32_stat["mean_ms"] / max(warm_stat["mean_ms"], 1e-6), 2) if warm_stat["mean_ms"] > 0 else 0.0, fp16_vram_mb),
        ("FP16 Early Exit (No Tumor)", fp16_notumor_stat["mean_ms"], fp16_notumor_stat["median_ms"], fp16_notumor_stat["fps"], round(fp32_stat["mean_ms"] / max(fp16_notumor_stat["mean_ms"], 1e-6), 2) if fp16_notumor_stat["mean_ms"] > 0 else 0.0, fp16_vram_mb),
    ]
    csv_tmp = out_dir / "benchmark_summary.csv.tmp"
    with open(csv_tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["mode", "mean_ms", "median_ms", "fps", "speedup_vs_fp32", "peak_vram_mb"])
        w.writerows(rows)
    os.replace(csv_tmp, out_dir / "benchmark_summary.csv")

    _plot_benchmark(rows, summary["postprocess_quality"], out_dir / "benchmark_latency_and_postprocess.png")
    return summary


def _plot_benchmark(rows: list[tuple], post_q: dict, out_path: Path) -> None:
    valid_rows = [r for r in rows if r[1] > 0]
    if not valid_rows:
        return
    labels = [r[0] for r in valid_rows]
    means = [r[1] for r in valid_rows]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    colors = ["#64748B", "#2563EB", "#0D9488", "#16A34A", "#F59E0B"][: len(valid_rows)]
    bars = axes[0].barh(labels, means, color=colors)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Độ trễ trung bình (ms / ảnh, ↓ thấp hơn tốt hơn)")
    axes[0].set_title("Tối ưu Suy luận: FP16, Early Exit & Image Embedding Cache")
    axes[0].set_xlim(0, max(means) * 1.25)
    axes[0].grid(axis="x", alpha=0.3)
    for b, m in zip(bars, means):
        axes[0].text(m + max(means) * 0.02, b.get_y() + b.get_height() / 2, f"{m:.1f} ms", va="center", fontsize=9)

    if post_q.get("raw_dice_mean") is not None and post_q.get("post_dice_mean") is not None:
        raw_d = post_q["raw_dice_mean"] * 100.0
        post_d = post_q["post_dice_mean"] * 100.0
        b2 = axes[1].bar(["Raw Mask", "Hậu xử lý\nHình thái học"], [raw_d, post_d], color=["#3B82F6", "#0D9488"], width=0.45)
        axes[1].set_ylim(max(0.0, min(raw_d, post_d) - 5.0), min(100.0, max(raw_d, post_d) + 3.0))
        axes[1].set_ylabel("Dice Score (%)")
        axes[1].set_title(f"Ảnh hưởng Hậu xử lý Hình thái (n={post_q['n_with_gt_mask']})")
        axes[1].grid(axis="y", alpha=0.3)
        for b, val in zip(b2, [raw_d, post_d]):
            axes[1].text(b.get_x() + b.get_width() / 2, val + 0.25, f"{val:.2f}%", ha="center", fontweight="bold")
    else:
        fps_vals = [r[3] for r in valid_rows]
        b2 = axes[1].barh(labels, fps_vals, color=colors)
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Thông lượng (FPS, ↑ cao hơn tốt hơn)")
        axes[1].set_title("Thông lượng Suy luận theo Cấu hình")
        axes[1].set_xlim(0, max(fps_vals) * 1.25)
        axes[1].grid(axis="x", alpha=0.3)
        for b, val in zip(b2, fps_vals):
            axes[1].text(val + max(fps_vals) * 0.02, b.get_y() + b.get_height() / 2, f"{val:.1f} FPS", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _load_samples_from_ann(ann_path: Path, split: str, limit: int, root: Path) -> list[dict]:
    records = json.loads(ann_path.read_text(encoding="utf-8-sig"))
    if split:
        records = [r for r in records if str(r.get("split", "")) == split]
    if limit > 0:
        # Lấy cân bằng cả mẫu Có u và Không u nếu có đủ
        pos = [r for r in records if int(r.get("has_tumor", 0)) == 1]
        neg = [r for r in records if int(r.get("has_tumor", 0)) == 0]
        if pos and neg:
            n_neg = min(len(neg), max(1, limit // 3))
            n_pos = min(len(pos), limit - n_neg)
            records = pos[:n_pos] + neg[:n_neg]
        else:
            records = records[:limit]

    samples = []
    for i, r in enumerate(records):
        ip = Path(r["img_path"])
        if not ip.is_absolute():
            ip = root / ip
        bgr = read_image(ip, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt = None
        if r.get("has_mask") and r.get("mask_path"):
            mp = Path(r["mask_path"])
            if not mp.is_absolute():
                mp = root / mp
            raw_m = read_image(mp, cv2.IMREAD_GRAYSCALE)
            if raw_m is not None:
                gt = binarize_mask(raw_m) > 0
        samples.append({"key": f"{ip.name}_{i}", "path": str(ip), "rgb": rgb, "gt_mask": gt})
    return samples


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vit-ckpt", required=True, help="Đường dẫn checkpoint ViT-LoRA (Tuần 3)")
    ap.add_argument("--medsam-ckpt", default="checkpoints/medsam_vit_b.pth", help="Đường dẫn medsam_vit_b.pth gốc")
    ap.add_argument("--medsam-lora-ckpt", default=None, help="Đường dẫn checkpoint MedSAM-LoRA (Tuần 4)")
    ap.add_argument("--num-classes", type=int, default=4)
    ap.add_argument("--vit-lora-r", type=int, default=8)
    ap.add_argument("--vit-lora-alpha", type=float, default=16.0)
    ap.add_argument("--medsam-lora-r", type=int, default=8)
    ap.add_argument("--medsam-lora-alpha", type=float, default=16.0)
    ap.add_argument("--no-verify", action="store_true")

    ap.add_argument("--image", default=None, help="Đường dẫn 1 ảnh MRI đầu vào")
    ap.add_argument("--image-dir", default=None, help="Thư mục chứa nhiều ảnh MRI")
    ap.add_argument("--ann", default=None, help="File JSON annotation để chạy đánh giá / benchmark")
    ap.add_argument("--split", default="test")
    ap.add_argument("--root", default=".")
    ap.add_argument("--limit", type=int, default=30)

    ap.add_argument("--no-skull-crop", action="store_true")
    ap.add_argument("--no-clahe", action="store_true")
    ap.add_argument("--force-skull-crop", action="store_true", help="Ép bật cắt sọ ngay cả khi dùng --ann đã tiền xử lý")
    ap.add_argument("--force-clahe", action="store_true", help="Ép bật CLAHE ngay cả khi dùng --ann đã tiền xử lý")
    ap.add_argument("--threshold", type=float, default=0.35, help="Ngưỡng ngắt sớm P(Tumor)")
    ap.add_argument("--prompt-mode", choices=["hybrid", "box"], default="hybrid")
    ap.add_argument("--box-padding", type=float, default=0.0)
    ap.add_argument("--mask-threshold", type=float, default=0.5)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--cache-size", type=int, default=64)
    ap.add_argument("--merge-lora", action="store_true")
    ap.add_argument("--no-postprocess", action="store_true")

    ap.add_argument("--benchmark", action="store_true", help="Chạy đo tốc độ FP32 vs FP16 vs Early Exit vs Embedding Cache")
    ap.add_argument("--save-visuals", type=int, default=6, help="Số ảnh trực quan 5 cột tối đa cần lưu")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True, help="Thư mục lưu kết quả")
    args = ap.parse_args(argv)
    validate_device(args.device)

    # Ảnh trong dataset/*_annotations.json đã qua chuẩn hóa Tuần 1 (cắt sọ + CLAHE/Z-score);
    # mặc định tắt xử lý lặp để tránh double-crop/double-CLAHE làm sai lệch hộp & mask GT.
    is_preprocessed_ann = bool(args.ann and not args.image and not args.image_dir)
    use_skull_crop = bool(args.force_skull_crop) if is_preprocessed_ann else (not args.no_skull_crop)
    use_clahe = bool(args.force_clahe) if is_preprocessed_ann else (not args.no_clahe)
    if is_preprocessed_ann and not (args.force_skull_crop or args.force_clahe) and not (args.no_skull_crop and args.no_clahe):
        print("[Info] Phát hiện đầu vào --ann (đã tiền xử lý): tự động đặt use_skull_crop=False, use_clahe=False.", flush=True)

    cfg = PipelineConfig(
        use_skull_crop=use_skull_crop,
        use_clahe=use_clahe,
        detection_threshold=args.threshold,
        prompt_mode=args.prompt_mode,
        box_padding=args.box_padding,
        mask_threshold=args.mask_threshold,
        use_fp16=not args.no_fp16,
        enable_embedding_cache=not args.no_cache,
        cache_max_size=args.cache_size,
        merge_lora_weights=args.merge_lora,
        postprocess=PostProcessConfig(enabled=not args.no_postprocess),
    )

    pipeline = BrainTumorCascadedPipeline.from_checkpoints(
        vit_ckpt=args.vit_ckpt,
        medsam_base_ckpt=args.medsam_ckpt,
        medsam_lora_ckpt=args.medsam_lora_ckpt,
        num_classes=args.num_classes,
        vit_lora_r=args.vit_lora_r,
        vit_lora_alpha=args.vit_lora_alpha,
        medsam_lora_r=args.medsam_lora_r,
        medsam_lora_alpha=args.medsam_lora_alpha,
        config=cfg,
        device=args.device,
        verify_medsam_md5=not args.no_verify,
    )

    samples: list[dict] = []
    if args.image:
        bgr = read_image(args.image, cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f"Không đọc được ảnh: {args.image}")
        samples.append({"key": Path(args.image).name, "path": args.image, "rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "gt_mask": None})
    elif args.image_dir:
        img_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        img_files = [p for p in sorted(Path(args.image_dir).glob("*")) if p.is_file() and p.suffix.lower() in img_exts]
        if args.limit > 0:
            img_files = img_files[: args.limit]
        for p in img_files:
            bgr = read_image(p, cv2.IMREAD_COLOR)
            if bgr is not None:
                samples.append({"key": p.name, "path": str(p), "rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "gt_mask": None})
    elif args.ann:
        samples = _load_samples_from_ann(Path(args.ann), split=args.split, limit=args.limit, root=Path(args.root))
    else:
        raise SystemExit("Cần truyền một trong các tham số: --image, --image-dir hoặc --ann.")

    if not samples:
        raise SystemExit("Không nạp được ảnh MRI hợp lệ nào.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for idx, s in enumerate(samples):
        res = pipeline.predict(s["rgb"], input_color="rgb", image_key=s["key"], return_cropped=idx < args.save_visuals)
        item = {"file": s["key"], **res.to_summary_dict()}
        summaries.append(item)
        if idx < args.save_visuals:
            save_pipeline_visual(
                s["rgb"],
                res,
                out_dir / "visuals" / f"sample_{idx:03d}_{Path(s['key']).stem}.png",
                gt_mask=s.get("gt_mask"),
                title_prefix=f"{Path(s['key']).name} — ",
            )

    save_json_atomic(out_dir / "predictions.json", summaries)
    print(f"Đã suy luận {len(summaries)} ảnh | Cache stats: {pipeline.embedding_cache.stats()}")

    if args.benchmark:
        bench = run_benchmark(pipeline, samples, out_dir)
        print(json.dumps(bench, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
