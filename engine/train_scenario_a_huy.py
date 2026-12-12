"""Train ViT-LoRA on Indk214 and BRISC 2025; evaluate a frozen run on Navoneel."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import cv2
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve
import torch
import torch.nn.functional as F

from data.medsam_huy_week4 import file_digest
from data.prepare_scenario_a_huy import load_json, prepare_image
from engine._common import remap_vit_lora_state_dict, safe_torch_load, validate_device
from engine.eval_cross_dataset_scenario_a import evaluate_binary_zero_shot_probs, plot_scenario_a_diagnostics
from engine.train_vit_lora_huy import atomic_checkpoint, atomic_csv, atomic_json, frozen_digest, load_trainable
from experiments.vit_data import collect_samples
from models.vit_lora import MODEL_NAME, ViTLoRA

SOURCES = ("indk214", "brisc2025")
CLASS_NAMES = ("no_tumor", "glioma", "meningioma", "pituitary")
THRESHOLDS = tuple(i / 100 for i in range(5, 100, 5))


def make_model(backbone_path, device, vit_config=None):
    model = ViTLoRA(
        num_classes=4,
        lora_r=8,
        lora_alpha=16,
        use_box_head=False,
        model_name=str(backbone_path or MODEL_NAME),
        pretrained=(vit_config is None),
        vit_config=vit_config,
        local_files_only=backbone_path is not None,
        input_norm="none",
    )
    backbone = model.backbone.get_base_model()
    if hasattr(backbone, "set_attn_implementation"):
        backbone.set_attn_implementation("sdpa")
    return model.to(device)


def use_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def batch_input(values, selection, device, train=False):
    batch = torch.from_numpy(values[selection]).to(device=device).float().div_(127.5).sub_(1)
    if train:
        flip = torch.rand(len(batch), 1, 1, device=device) < 0.5
        batch = torch.where(flip, batch.flip((-1,)), batch)
        gain = 0.90 + 0.20 * torch.rand(len(batch), 1, 1, device=device)
        shift = 0.08 * (torch.rand(len(batch), 1, 1, device=device) - 0.5)
        batch = (batch * gain + shift).clamp_(-1, 1)
    return batch.unsqueeze(1).expand(-1, 3, -1, -1)


def probabilities(model, values, indices, device, batch_size):
    model.eval()
    chunks = []
    amp = str(device).startswith("cuda")
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            selection = indices[start:start + batch_size]
            with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                logits = model(batch_input(values, selection, device))
            chunks.append(logits.float().softmax(dim=-1).cpu().numpy())
    return np.concatenate(chunks)


def source_validation(rows, y, probs):
    per_source = {}
    datasets = np.asarray([row["dataset"] for row in rows])
    for dataset in SOURCES:
        mask = datasets == dataset
        if set(y[mask] > 0) != {False, True}:
            raise ValueError(f"Source validation lacks a binary class: {dataset}")
        per_source[dataset] = evaluate_binary_zero_shot_probs(y[mask] > 0, probs[mask], THRESHOLDS)
    macro_auc = float(np.mean([metrics["binary_roc_auc"] for metrics in per_source.values()]))
    curve = [
        {"threshold": tau,
         "macro_balanced_accuracy": float(np.mean([
             metrics["thresholds"][f"{tau:.2f}"]["macro_recall"] for metrics in per_source.values()
         ]))}
        for tau in THRESHOLDS
    ]
    selected = max(curve, key=lambda point: (point["macro_balanced_accuracy"], -abs(point["threshold"] - 0.50)))
    return per_source, macro_auc, curve, selected


def train(args, vit_config=None):
    device = validate_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.prepared / "source_manifest.json"
    audit_path = args.prepared / "source_audit.json"
    rows = load_json(manifest_path)
    audit = load_json(audit_path)
    values = np.load(args.prepared / "source_images.npy", mmap_mode="r")
    try:
        side = audit["image_size"]
        if values.shape != (len(rows), side, side) or values.dtype != np.uint8:
            raise ValueError("Prepared cache does not match the source manifest")
        if {row["dataset"] for row in rows} != set(SOURCES):
            raise ValueError("Training accepts only the Indk214 and BRISC 2025 source datasets")
        train_idx = np.asarray([i for i, r in enumerate(rows) if r["keep"] and r["split"] == "train"], dtype=int)
        val_idx = np.asarray([i for i, r in enumerate(rows) if r["keep"] and r["split"] == "val"], dtype=int)
        for name, indices in (("train", train_idx), ("val", val_idx)):
            if {(rows[i]["dataset"], rows[i]["label"]) for i in indices} != {
                (d, label) for d in SOURCES for label in range(4)
            }:
                raise ValueError(f"Each source class must be present in {name}")
        if side != 224:
            raise ValueError("This ViT uses 224x224 inputs")
        y = np.asarray([row["label"] for row in rows], dtype=np.int64)
        val_rows = [rows[i] for i in val_idx]
        val_y = y[val_idx]

        torch.manual_seed(args.seed)
        model = make_model(args.backbone, device, vit_config=vit_config)
        base_hash = frozen_digest(model)
        adapter = [p for name, p in model.named_parameters() if p.requires_grad and "lora_" in name]
        head = list(model.head.parameters())
        optimizer = torch.optim.AdamW([{"params": adapter, "lr": 3e-4}, {"params": head, "lr": 1e-3}], weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        amp = str(device).startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        identity = dict(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, image_size=side,
                        source_manifest_sha256=file_digest(manifest_path), source_audit_sha256=file_digest(audit_path),
                        frozen_backbone_sha256=base_hash, model_name=MODEL_NAME, lora_r=8, lora_alpha=16,
                        classifier_classes=list(CLASS_NAMES), attention=model.backbone.config._attn_implementation,
                        amp=amp, device=torch.cuda.get_device_name() if amp else "cpu",
                        torch_version=str(torch.__version__), numpy_version=np.__version__)
        best_path, latest_path = args.out / "best_adapter.pt", args.out / "latest.pt"
        history, best_score, start, best_payload = [], -np.inf, 1, None
        if latest_path.exists():
            if not args.resume:
                raise FileExistsError(f"Run already exists in {args.out}; use --resume for the same run.")
            latest = safe_torch_load(latest_path, map_location="cpu", allow_unsafe_fallback=True)
            if latest["config"] != identity:
                raise ValueError("Resume configuration differs from the existing run")
            remapped = remap_vit_lora_state_dict(latest["model_state"], model.state_dict().keys())
            load_trainable(model, remapped)
            optimizer.load_state_dict(latest["optimizer"])
            scheduler.load_state_dict(latest["scheduler"])
            scaler.load_state_dict(latest["scaler"])
            history = latest["history"]
            best_score = float(latest["best_score"])
            start = int(latest["epoch"]) + 1
            best_payload = latest["best_payload"]
            atomic_checkpoint(best_path, best_payload)
        print(f"Training sources: {len(train_idx)} train, {len(val_idx)} val. Device={identity['device']}.",
              flush=True)
        for epoch in range(start, args.epochs + 1):
            torch.manual_seed(args.seed + epoch)
            model.train()
            order = np.random.default_rng(args.seed + epoch).permutation(train_idx)
            losses = torch.zeros((), device=device)
            started = time.perf_counter()
            for offset in range(0, len(order), args.batch_size):
                indices = order[offset:offset + args.batch_size]
                inputs = batch_input(values, indices, device, train=True)
                labels = torch.from_numpy(y[indices]).to(device=device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                    logits = model(inputs)
                    loss = F.cross_entropy(logits, labels, label_smoothing=0.05)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                losses += loss.detach() * len(indices)
                step = offset // args.batch_size + 1
                if step % 125 == 0:
                    print(f"Epoch {epoch}/{args.epochs}, train {min(offset+args.batch_size,len(order))}/{len(order)}",
                          flush=True)
            scheduler.step()
            val_probs = probabilities(model, values, val_idx, device, args.batch_size)
            val_loss = float(-np.log(np.clip(val_probs[np.arange(len(val_y)), val_y], 1e-9, 1)).mean())
            tumor_prob = val_probs[:, 1:].sum(axis=1)
            by_source, mean_val_auc, threshold_curve, selected = source_validation(val_rows, val_y, tumor_prob)
            train_loss = float(losses.item() / len(order))
            if not np.isfinite([train_loss, val_loss, mean_val_auc]).all():
                raise FloatingPointError("Nonfinite loss or validation metric. Last complete checkpoint preserved.")
            line = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_macro_binary_roc_auc=mean_val_auc,
                        val_indk214_roc_auc=by_source["indk214"]["binary_roc_auc"],
                        val_brisc2025_roc_auc=by_source["brisc2025"]["binary_roc_auc"],
                        source_threshold=selected["threshold"], seconds=round(time.perf_counter()-started, 2))
            history.append(line)
            if mean_val_auc > best_score or best_payload is None:
                best_score = mean_val_auc
                best_payload = dict(model_state=model.trainable_state_dict(), config=identity, epoch=epoch,
                                    threshold=selected["threshold"], validation_auc=mean_val_auc,
                                    threshold_criterion=selected, threshold_curve=threshold_curve,
                                    validation_source_auc={s: by_source[s]["binary_roc_auc"] for s in SOURCES})
            latest = dict(config=identity, epoch=epoch, history=history, best_score=best_score,
                          model_state=model.trainable_state_dict(), best_payload=best_payload,
                          optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict())
            atomic_checkpoint(latest_path, latest)
            atomic_checkpoint(best_path, best_payload)
            atomic_csv(args.out / "training_history.csv", history)
            print(f"Epoch {epoch}: {train_loss:.4f} train loss, {mean_val_auc:.4f} source validation AUC, "
                  f"best epoch {best_payload['epoch']} ({line['seconds']:.1f}s)", flush=True)
        if not best_path.is_file():
            raise RuntimeError("No completed source training epoch")
        best = safe_torch_load(best_path, map_location="cpu", allow_unsafe_fallback=True)
        atomic_json(args.out / "selection.json", {k: v for k, v in best.items() if k != "model_state"})
    finally:
        del values


def evaluate(args, vit_config=None, expected_counts: tuple[int, int] | None = (253, 155)):
    device = validate_device(args.device)
    selected = safe_torch_load(args.checkpoint, map_location="cpu", allow_unsafe_fallback=True)
    model = make_model(args.backbone, device, vit_config=vit_config)
    if frozen_digest(model) != selected["config"]["frozen_backbone_sha256"]:
        raise ValueError("Pretrained backbone does not match the one used for training")
    remapped = remap_vit_lora_state_dict(selected["model_state"], model.state_dict().keys())
    load_trainable(model, remapped)
    samples, _ = collect_samples("ds1", args.navoneel)
    y_true = np.asarray([sample.label for sample in samples], dtype=int)
    if expected_counts is not None and (len(y_true), int(y_true.sum())) != expected_counts:
        raise ValueError(f"Expected Navoneel counts {expected_counts}, got {(len(y_true), int(y_true.sum()))}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        images = np.stack(list(pool.map(lambda sample: prepare_image(sample.path, 224), samples)))
    all_probs = probabilities(model, images, np.arange(len(samples)), device, args.batch_size)
    prob = all_probs[:, 1:].sum(axis=1).clip(0, 1)
    threshold = float(selected["threshold"])
    metrics = evaluate_binary_zero_shot_probs(y_true, prob, sorted({threshold, 0.35, 0.40, 0.50}))
    primary = metrics["thresholds"][f"{threshold:.2f}"]
    roc_f, roc_t, roc_tau = roc_curve(y_true, prob, drop_intermediate=False)
    precision, recall, pr_tau = precision_recall_curve(y_true, prob)
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_csv(args.out / "roc_curve.csv", [
        {"false_positive_rate": f, "true_positive_rate": t, "threshold": p if np.isfinite(p) else ""}
        for f, t, p in zip(roc_f, roc_t, roc_tau)
    ])
    atomic_csv(args.out / "precision_recall_curve.csv", [
        {"precision": p, "recall": r, "threshold": pr_tau[i] if i < len(pr_tau) else ""}
        for i, (p, r) in enumerate(zip(precision, recall))
    ])
    atomic_csv(args.out / "confusion_matrix.csv", [
        {"true_label": name, "pred_no_tumor": neg, "pred_tumor": pos}
        for name, (neg, pos) in zip(("no_tumor", "tumor"), primary["confusion_matrix"])
    ])
    atomic_csv(args.out / "predictions_navoneel.csv", [
        {"sample_id": sample.path.relative_to(args.navoneel).as_posix(), "true_tumor": sample.label,
         "p_tumor": float(prob[i]), "predicted_tumor": int(prob[i] >= threshold),
         **{f"p_{label}": float(all_probs[i, j]) for j, label in enumerate(CLASS_NAMES)}}
        for i, sample in enumerate(samples)
    ])
    summary = dict(
        protocol="Train and select on Indk214 + BRISC 2025; evaluate once on all Navoneel",
        selection="Maximum mean source validation ROC-AUC across datasets; ties keep earlier epoch. "
                  "Threshold maximizes mean source balanced accuracy on a 0.05-step grid; ties prefer 0.50.",
        checkpoint_sha256=file_digest(args.checkpoint),
        checkpoint_epoch=selected["epoch"], chosen_threshold=threshold,
        source_validation_roc_auc=selected["validation_source_auc"],
        pr_auc_trapezoid=float(auc(recall, precision)),
        **{k: v for k, v in metrics.items() if k not in ("roc_curve", "pr_curve")},
    )
    atomic_json(args.out / "summary.json", summary)
    plot_scenario_a_diagnostics(metrics, threshold, args.out / "navoneel_zero_shot.png",
                                title_prefix="Indk214 + BRISC 2025 → Navoneel (253 ảnh) | ViT-LoRA Zero-shot")
    print(f"Navoneel n={len(samples)}, ROC-AUC={metrics['binary_roc_auc']:.4f}, "
          f"AP={metrics['pr_auc_ap']:.4f}, confusion={primary['confusion_matrix']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train_parser = modes.add_parser("train")
    train_parser.add_argument("--prepared", type=Path, required=True)
    train_parser.add_argument("--epochs", type=int, default=5)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--resume", action="store_true")
    eval_parser = modes.add_parser("evaluate")
    eval_parser.add_argument("--checkpoint", type=Path, required=True)
    eval_parser.add_argument("--navoneel", type=Path, required=True)
    for p in (train_parser, eval_parser):
        p.add_argument("--device", default=use_device())
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--batch-size", type=int, default=20)
        p.add_argument("--backbone", type=Path, help="Pretrained ViT-Base/16 ImageNet snapshot")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.mode == "train" and args.epochs < 1):
        parser.error("Batch size and epoch count must be positive")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    if args.mode == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
