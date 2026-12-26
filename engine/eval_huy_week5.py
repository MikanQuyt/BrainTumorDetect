"""Evaluate Huy's Week 3/4 checkpoints through the Week 5 cascade."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score

from data.medsam_huy_week4 import file_digest, json_digest
from data.prepare_huy_week3 import image_digest, validate_split
from data.skull_crop import read_image, write_png
from engine._common import validate_device
from engine.train_vit_lora_huy import atomic_csv, atomic_json, frozen_digest, load_trainable
from experiments.vit_data import pixel_digest
from models.cascaded_pipeline import BrainTumorCascadedPipeline, PipelineConfig
from models.medsam_lora import MedSamLoRA
from models.vit_lora import ViTLoRA
from utils.metrics import box_iou_score, classification_metrics, dice_score, iou_score

ROOT = Path(__file__).resolve().parents[1]
DS1_CLASSES = ("no_tumor", "tumor")
DS2_CLASSES = ("no_tumor", "glioma", "meningioma", "pituitary")
WEEK3 = ROOT / "reports/tuan3/vit_lora_huy/results"
WEEK4 = ROOT / "reports/tuan4/medsam_lora_huy/results"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_vit(checkpoint, records, plan, dataset, backbone_path):
    identity = checkpoint["identity"]
    task = "binary" if dataset == "ds1" else "multiclass"
    if (checkpoint["format_version"] != 1 or identity["dataset"] != dataset
            or identity["fold"] != plan["fold"] or identity["task"] != task
            or identity["records_sha256"] != json_digest(records)
            or identity["data_sha256"] != json_digest({"records": records, "split": plan})):
        raise ValueError(f"Wrong data, task or fold for {dataset}, fold {plan['fold']}")
    model = ViTLoRA(num_classes=2 if dataset == "ds1" else 4,
                    lora_r=8, lora_alpha=16, use_box_head=dataset == "ds2",
                    model_name=str(backbone_path or identity["config"]["model_name"]),
                    local_files_only=backbone_path is not None)
    if checkpoint["frozen_sha256"] != frozen_digest(model):
        raise ValueError("ViT backbone does not match the frozen Week 3 model")
    load_trainable(model, checkpoint["model_state"])
    return model


def load_medsam(args, week4_dir: Path = WEEK4):
    ck = torch.load(args.assets / "medsam_lora_ds2.pth", map_location="cpu", weights_only=True)
    selected = read_json(Path(week4_dir) / "padding_selection.json")
    identity = ck["identity"]
    if (ck["format_version"] != 1 or ck["epoch"] != selected["best_epoch"]
            or identity != selected["identity"] or identity["medsam_sha256"] != file_digest(args.medsam)):
        raise ValueError("Expected the Week 4 adapter and its exact base")
    model = MedSamLoRA.from_checkpoint(args.medsam, lora_r=identity["lora_r"],
                                      lora_alpha=identity["lora_alpha"], device=args.device)
    load_trainable(model, ck["model_state"])
    return model, selected["selected_padding"], ck["epoch"]


def make_pipeline(vit, medsam, dataset, threshold, padding, device):
    config = PipelineConfig(
        detection_threshold=threshold,
        auto_prompt_mode="weakly_supervised" if dataset == "ds1" else "box_head",
        prompt_mode="box",
        box_padding=padding,
        use_fp16=device.startswith("cuda"),
        use_fp16_vit=False,
        vit_interpolation=cv2.INTER_LINEAR,
        enable_embedding_cache=False,
    )
    return BrainTumorCascadedPipeline(vit, medsam, config=config, device=device)


def read_truth(path, shape, positive):
    mask = read_image(path, cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != shape:
        raise ValueError(f"Unreadable/misaligned reference mask: {path}; expected {shape}")
    if mask.max() == 1:
        mask = mask == 1
    else:
        mask = mask > 127
    if bool(mask.any()) != positive:
        raise ValueError(f"Mask conflicts with the reference image label: {path}")
    return mask


def masks_at(out, sample_id):
    rel_src = Path(sample_id)
    if rel_src.is_absolute() or ".." in rel_src.parts:
        raise ValueError(f"Unsafe sample_id path: {sample_id!r}")
    relative = rel_src.with_name(rel_src.name + ".png")
    base = (Path(out) / "masks").resolve()
    paths = {}
    for kind in ("raw", "final"):
        candidate = (base / kind / relative).resolve()
        if not candidate.is_relative_to(base / kind):
            raise ValueError(f"Path traversal blocked for sample_id={sample_id!r}")
        paths[kind] = candidate
    return paths


def mask_scores(raw, final, truth):
    return {
        "gt_pixels": int(truth.sum()),
        "dice_raw": dice_score(raw, truth),
        "iou_raw": iou_score(raw, truth),
        "dice_final": dice_score(final, truth),
        "iou_final": iou_score(final, truth),
    }


def evaluate_fold(args, dataset, fold, records, plan, medsam, padding, threshold, checkpoint):
    validate_split(records, plan)
    vit = load_vit(checkpoint, records, plan, dataset, args.vit_base)
    pipeline = make_pipeline(vit, medsam, dataset, threshold, padding, args.device)
    targets = [records[i] for i in plan["test"]]
    if args.smoke:
        with_mask = [r for r in targets if r["has_mask"]]
        choice = [r for r in targets if r["has_tumor"]][:4]
        targets = (with_mask or choice)[:4] + [r for r in targets if not r["has_tumor"]][:2]
    print(f"{dataset} fold {fold}, epoch {checkpoint['epoch']}, tau={threshold}, n={len(targets)}", flush=True)

    rows = []
    for record in targets:
        sample_id = record["sample_id"]
        source = args.root / record["source_image"]
        bgr = read_image(source)
        if bgr is None or pixel_digest(source) != record["raw_pixel_digest"]:
            raise ValueError(f"Input differs from Week 3: {source}")
        pred = pipeline.predict(bgr, input_color="bgr", image_key=sample_id, return_cropped=True)
        if (list(pred.crop_box) != record["crop_box"]
                or image_digest(cv2.cvtColor(pred.cropped_rgb, cv2.COLOR_RGB2BGR)) != record["crop_pixel_digest"]):
            raise ValueError(f"Week 3 crop differs during independent image-only inference: {source}")
        if (pred.final_mask_orig.shape != bgr.shape[:2] or pred.has_tumor == pred.early_exit
                or not 0 <= pred.tumor_prob <= 1
                or (pred.early_exit and (pred.box_orig is not None or pred.final_mask_orig.any()))
                or (not pred.early_exit and (pred.box_orig is None or not np.isfinite(pred.box_orig).all()))):
            raise ValueError(f"Invalid cascade output: {sample_id}")
        row = {
            "sample_id": sample_id, "source": record["source"], "fold": fold,
            "true_class": record["sub_class_label"], "true_tumor": record["has_tumor"],
            "height": pred.orig_shape[0], "width": pred.orig_shape[1],
            "detector_threshold": threshold, "checkpoint_epoch": checkpoint["epoch"],
            "pred_tumor": int(pred.has_tumor), "early_exit": int(pred.early_exit),
            "p_tumor": pred.tumor_prob, "argmax_class": pred.pred_class,
            "cascade_class": int(np.argmax(pred.class_probs[1:]) + 1) if pred.has_tumor else 0,
            "class_probs": json.dumps(pred.class_probs),
            "crop_box_xyxy": json.dumps(list(pred.crop_box)),
            "auto_box_xyxy": json.dumps(pred.box_orig.tolist()) if pred.box_orig is not None else "",
            "raw_pixels": int(pred.raw_mask_orig.sum()), "final_pixels": int(pred.final_mask_orig.sum()),
            "gt_pixels": None, "dice_raw": None, "iou_raw": None,
            "dice_final": None, "iou_final": None, "box_iou": None,
            "inference_ms": pred.timings_ms["total"],
        }
        if record["has_mask"]:
            truth_path = source.with_name(source.stem + "_mask.png")
            truth = read_truth(truth_path, bgr.shape[:2], positive=True)
            if int(truth.sum()) != record["mask_area_pixels"]:
                raise ValueError(f"Reference mask differs from annotation: {truth_path}")
            row.update(mask_scores(pred.raw_mask_orig, pred.final_mask_orig, truth))
            row["box_iou"] = (box_iou_score(pred.box_orig, record["gt_box_orig"])
                              if pred.box_orig is not None else 0.0)
        if dataset == "ds1" or record["has_mask"]:
            for kind, path in masks_at(args.out, sample_id).items():
                path.parent.mkdir(parents=True, exist_ok=True)
                mask = pred.raw_mask_orig if kind == "raw" else pred.final_mask_orig
                write_png(path, mask.astype(np.uint8) * 255)
        rows.append(row)
        if len(rows) % 50 == 0:
            print(f"{dataset}/{fold}: {len(rows)}/{len(targets)}", flush=True)
    atomic_csv(args.out / f"{dataset}_fold_{fold:02d}.csv", rows)
    return rows


def detector_summary(rows):
    if not rows:
        return {
            "n": 0, "tp": 0, "tn": 0, "fp": 0, "fn": 0,
            "accuracy": None, "recall": None, "specificity": None,
            "precision": None, "f1": None, "roc_auc": None,
            "early_exit": 0, "n_final_nonempty": 0, "n_negative_final_nonempty": 0,
        }
    truth = np.array([r["true_tumor"] for r in rows], dtype=bool)
    pred = np.array([r["pred_tumor"] for r in rows], dtype=bool)
    tp, tn = int((truth & pred).sum()), int((~truth & ~pred).sum())
    fp, fn = int((~truth & pred).sum()), int((truth & ~pred).sum())
    return {
        "n": len(rows), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": (tp + tn) / len(rows),
        "recall": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "roc_auc": roc_auc_score(truth, [r["p_tumor"] for r in rows]) if 0 < sum(truth) < len(rows) else None,
        "early_exit": int((~pred).sum()),
        "n_final_nonempty": sum(r["final_pixels"] > 0 for r in rows),
        "n_negative_final_nonempty": sum(r["true_tumor"] == 0 and r["final_pixels"] > 0 for r in rows),
    }


def segmentation_summary(rows):
    result = {"n": len(rows), "early_exit": sum(r["early_exit"] for r in rows),
              "n_final_empty": sum(r["final_pixels"] == 0 for r in rows)}
    for key in ("dice_raw", "iou_raw", "dice_final", "iou_final", "box_iou"):
        values = np.array([r[key] for r in rows if r.get(key) is not None], dtype=float)
        if values.size:
            result[key] = {"mean": float(values.mean()), "median": float(np.median(values)),
                           "sd": float(values.std(ddof=1)) if len(values) > 1 else None}
    return result


def summarize_ds2(rows):
    by_source = {name: [r for r in rows if r["source"] == name] for name in ("classification", "segmentation")}
    classes = [r["true_class"] for r in by_source["classification"]]
    probs = [json.loads(r["class_probs"]) for r in by_source["classification"]]
    cm_cascade = confusion_matrix(classes, [r["cascade_class"] for r in by_source["classification"]],
                                  labels=list(range(len(DS2_CLASSES))))
    cm_total = int(cm_cascade.sum())
    return {
        "detection_all": detector_summary(rows),
        "detection_classification": detector_summary(by_source["classification"]),
        "classification_argmax": classification_metrics(classes, probs, DS2_CLASSES) if classes else {},
        "classification_cascade_accuracy": float(cm_cascade.trace() / cm_total) if cm_total > 0 else None,
        "classification_cascade_confusion": cm_cascade.tolist(),
        "segmentation": segmentation_summary(by_source["segmentation"]),
        "segmentation_by_class": {
            name: segmentation_summary([r for r in by_source["segmentation"] if r["true_class"] == idx])
            for idx, name in enumerate(DS2_CLASSES) if idx
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Root containing the raw dataset directory")
    parser.add_argument("--prepared", type=Path, required=True, help="Verified Week 3 annotation directory")
    parser.add_argument("--assets", type=Path, required=True, help="Week 3 and Week 4 adapter directory")
    parser.add_argument("--medsam", type=Path, required=True, help="Original medsam_vit_b.pth")
    parser.add_argument("--vit-base", type=Path, help="Local Hugging Face snapshot of the original ViT")
    parser.add_argument("--week3-results", type=Path, default=WEEK3, help="Week 3 results directory")
    parser.add_argument("--week4-results", type=Path, default=WEEK4, help="Week 4 results directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", choices=["all", "ds1", "ds2"], default="all")
    parser.add_argument("--smoke", action="store_true", help="Exercise paths without writing study-level summaries")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    validate_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    plans = read_json(args.assets / "data_splits.json")
    thresholds = {
        "ds1": read_json(args.week3_results / "ds1/cv_summary.json")["per_fold_thresholds"],
        "ds2": [read_json(args.week3_results / "ds2/fold_01/threshold_selection.json")["best"]["threshold"]],
    }
    medsam, padding, epoch = load_medsam(args, week4_dir=args.week4_results)
    datasets = ("ds1", "ds2") if args.suite == "all" else (args.suite,)
    for dataset in datasets:
        records = read_json(args.prepared / f"{dataset}_annotations.json")
        if dataset == "ds2":
            manifest = read_json(args.week4_results / "data_manifest.json")
            if (manifest["records_sha256"] != json_digest(records)
                    or manifest["split_sha256"] != json_digest(plans[dataset][0])):
                raise ValueError("DS2 inputs do not match the Week 4 test partition")
        rows, checkpoints = [], []
        for plan in plans[dataset]:
            fold = plan["fold"]
            if args.smoke and fold > 1:
                break
            path = args.assets / (f"vit_ds1_fold{fold}.pth" if dataset == "ds1" else "vit_ds2.pth")
            ck = torch.load(path, map_location="cpu", weights_only=True)
            result = evaluate_fold(args, dataset, fold, records, plan, medsam, padding,
                                   thresholds[dataset][fold - 1], ck)
            rows.extend(result)
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
            checkpoints.append({"fold": fold, "epoch": ck["epoch"], "sha256": file_digest(path),
                                "validation_threshold": thresholds[dataset][fold - 1]})
        if args.smoke:
            print(f"Smoke {dataset}: {len(rows)} real scans, {sum(r['early_exit'] for r in rows)} early exits", flush=True)
            continue
        sources = Counter(r["source"] for r in rows)
        expected = ({"classification": 253} if dataset == "ds1"
                    else {"classification": 1032, "segmentation": 329})
        if sources != expected or len({r["sample_id"] for r in rows}) != len(rows):
            raise ValueError(f"Coverage differs from Week 3: {sources}")
        summary = ({"detection_all": detector_summary(rows),
                    "per_fold": {str(f): detector_summary([r for r in rows if r["fold"] == f]) for f in range(1, 6)}}
                   if dataset == "ds1" else summarize_ds2(rows))
        config = asdict(PipelineConfig(box_padding=padding, use_fp16=args.device.startswith("cuda"),
                                       use_fp16_vit=False, vit_interpolation=cv2.INTER_LINEAR,
                                       enable_embedding_cache=False, prompt_mode="box",
                                       auto_prompt_mode="weakly_supervised" if dataset == "ds1" else "box_head"))
        config.pop("detection_threshold")
        summary["protocol"] = {
            "config": config, "vit_folds": checkpoints,
            "medsam_epoch": epoch, "medsam_adapter_sha256": file_digest(args.assets / "medsam_lora_ds2.pth"),
            "medsam_base_sha256": file_digest(args.medsam),
            "split_manifest_sha256": file_digest(args.assets / "data_splits.json"),
            "device": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else args.device,
            "torch_version": torch.__version__, "opencv_version": cv2.__version__,
        }
        atomic_csv(args.out / f"{dataset}_predictions.csv", rows)
        atomic_json(args.out / f"{dataset}_summary.json", summary)
        print(f"Completed {dataset}: {len(rows)} scans", flush=True)


if __name__ == "__main__":
    main()
