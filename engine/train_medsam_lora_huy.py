"""Huy Week 4: MedSAM-LoRA on the verified DS2 split; paired 0%/8% box padding.

Run stages separately: prompts -> probe -> train -> evaluate. See the Week 4 notebook.
Test images never select checkpoints, early stopping, detector threshold or padding.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.medsam_huy_week4 import (HuyMedSAMDataset, collate_segmentation, file_digest,
                                   json_digest, load_split, padded_boxes, read_rgb)
from engine.train_vit_lora_huy import (atomic_checkpoint, atomic_csv, atomic_json,
                                      frozen_digest, load_trainable, restore_rng,
                                      rng_state, seed_everything)
from models.medsam_lora import MedSamLoRA, jitter_boxes
from models.medsam_lora_huy import decode_embeddings, enable_gradient_checkpointing
from utils.losses import SegmentationLoss
from utils.metrics import dice_score, hd95, iou_score

ROOT = Path(__file__).resolve().parents[1]
PADDINGS = (0.0, 0.08)
CLASSES = {1: 'glioma', 2: 'meningioma', 3: 'pituitary'}


def sync_outputs(args):
    """Copy complete files atomically; Drive for desktop handles the cloud upload."""
    if args.sync_dir is None:
        return
    target = args.sync_dir
    target.mkdir(parents=True, exist_ok=True)
    for source in sorted(args.out.iterdir()):
        if not source.is_file() or source.suffix not in ('.pth', '.json', '.csv', '.png'):
            continue
        dest = target / source.name
        if dest.exists() and dest.stat().st_size == source.stat().st_size and dest.stat().st_mtime_ns >= source.stat().st_mtime_ns:
            continue
        temp = dest.with_name(dest.name + '.tmp')
        shutil.copy2(source, temp)
        os.replace(temp, dest)


def versions():
    return {name: importlib.metadata.version(name) for name in
            ('torch', 'torchvision', 'segment-anything', 'numpy', 'transformers', 'peft')}


def data_loader(records, args, train=False, epoch=0):
    dataset = HuyMedSAMDataset(records, args.root, train=train, seed=args.seed)
    dataset.epoch = epoch
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=train,
                      num_workers=args.workers, collate_fn=collate_segmentation,
                      generator=torch.Generator().manual_seed(args.seed + epoch),
                      pin_memory=args.device.startswith('cuda'), persistent_workers=False)


def amp_context(args):
    return torch.autocast(device_type=torch.device(args.device).type,
                          enabled=args.amp and args.device.startswith('cuda'), dtype=torch.float16)


def load_model(args):
    model = MedSamLoRA.from_checkpoint(args.medsam, lora_r=8, lora_alpha=16, device=args.device)
    if args.gradient_checkpointing:
        enable_gradient_checkpointing(model)
    return model


@torch.no_grad()
def export_prompts(args, partitions, manifest):
    """Only images enter ViT; save RAW boxes, never the already padded Week 3 CSV."""
    from models.vit_lora import ViTLoRA
    ck = torch.load(args.vit_checkpoint, map_location='cpu', weights_only=False)
    if ck.get('format_version') != 1 or ck['identity']['dataset'] != 'ds2':
        raise ValueError('Expected Huy Week 3 DS2 loss_best.pth')
    if ck['identity']['records_sha256'] != manifest['records_sha256']:
        raise ValueError('ViT checkpoint and DS2 annotations differ')
    selected = json.loads(args.vit_threshold.read_text(encoding='utf-8-sig'))['best']['threshold']
    if not 0.35 <= selected <= 0.40:
        raise ValueError('Expected the Week 3 threshold selected on validation')
    model = ViTLoRA(num_classes=4, lora_r=8, lora_alpha=16, use_box_head=True,
                    sfp_dim=128, model_name=ck['identity']['config']['model_name']).to(args.device)
    if frozen_digest(model) != ck['frozen_sha256']:
        raise ValueError('Frozen ViT backbone differs from Week 3; do not regenerate prompts')
    load_trainable(model, ck['model_state'])
    model.eval()
    rows = []
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    for part in ('val', 'test'):
        for index, record in enumerate(partitions[part]):
            image = cv2.resize(read_rgb(args.root / record['img_path']), (224, 224), interpolation=cv2.INTER_LINEAR)
            image = (image.astype(np.float32) / 255.0 - mean) / std
            tensor = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0).to(args.device)
            logits, boxes = model(tensor, return_box=True)
            probability = float(1 - logits.float().softmax(1)[0, 0])
            raw = boxes[0].float().cpu() * 1024
            padded_boxes(raw.unsqueeze(0), 0.0)  # Fail rather than store invalid coordinates.
            rows.append({'sample_id': record['sample_id'], 'split': part,
                         'p_tumor': probability, 'detected': probability >= selected,
                         'box_1024': raw.tolist()})
            if (index + 1) % 100 == 0:
                print(f'ViT raw prompts {part}: {index + 1}/{len(partitions[part])}', flush=True)
    payload = {'format_version': 1, 'manifest': manifest, 'threshold': selected,
               'vit_checkpoint_sha256': file_digest(args.vit_checkpoint),
               'vit_threshold_sha256': file_digest(args.vit_threshold),
               'box_padding_applied': 0.0, 'rows': rows}
    path = args.out / 'raw_vit_prompts.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8-sig')) != payload:
        raise ValueError('Prompt cache exists with different predictions; use a new output directory')
    atomic_json(path, payload)
    sync_outputs(args)
    print(f'Saved {len(rows)} raw ViT prompts; fixed threshold={selected:.2f}', flush=True)


def read_prompts(args, partitions, manifest):
    path = args.out / 'raw_vit_prompts.json'
    cache = json.loads(path.read_text(encoding='utf-8-sig'))
    if cache['format_version'] != 1 or cache['manifest'] != manifest or cache['box_padding_applied'] != 0:
        raise ValueError('Prompt cache does not match the verified dataset or contains padded boxes')
    expected = {(part, row['sample_id']) for part in ('val', 'test') for row in partitions[part]}
    actual = [(row['split'], row['sample_id']) for row in cache['rows']]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('Missing/duplicate prompt IDs or wrong split')
    for row in cache['rows']:
        padded_boxes(torch.tensor(row['box_1024']).unsqueeze(0), 0.0)
        if not 0 <= row['p_tumor'] <= 1 or row['detected'] != (row['p_tumor'] >= cache['threshold']):
            raise ValueError('Inconsistent detector gating in cache')
    return {r['sample_id']: r for r in cache['rows']}, file_digest(path)


def run_identity(args, manifest, prompt_hash):
    fields = ('epochs', 'patience', 'min_delta', 'lr_lora', 'lr_decoder', 'weight_decay',
              'batch_size', 'accumulation', 'seed', 'loss', 'amp', 'gradient_checkpointing', 'jitter')
    code = {name: file_digest(ROOT / name) for name in
            ('engine/train_medsam_lora_huy.py', 'data/medsam_huy_week4.py',
             'models/medsam_lora_huy.py', 'models/medsam_lora.py', 'models/vit_lora.py',
             'data/unified_dataset.py', 'data/prepare_huy_week3.py',
             'engine/train_vit_lora_huy.py', 'utils/losses.py', 'utils/metrics.py')}
    return {'format_version': 1, 'lora_r': 8, 'lora_alpha': 16,
            'dataset': manifest, 'prompt_cache_sha256': prompt_hash,
            'medsam_sha256': file_digest(args.medsam),
            'config': {key: getattr(args, key) for key in fields}, 'code': code}


def mask_from_logits(low, shape):
    # Official MedSAM inference: sigmoid THEN interpolate probability to original H,W.
    probability = F.interpolate(low.float().sigmoid(), size=shape, mode='bilinear', align_corners=False)
    return (probability[0, 0] > 0.5).cpu().numpy()


@torch.no_grad()
def validate(model, records, prompts, args, criterion):
    model.eval()
    total, n = 0.0, 0
    dices = {padding: [] for padding in PADDINGS}
    for batch in data_loader(records, args):
        image, target = batch['image'].to(args.device), batch['mask'].to(args.device)
        gt_boxes = batch['box'].to(args.device)
        raw = torch.tensor([prompts[s]['box_1024'] for s in batch['sample_id']], device=args.device)
        with amp_context(args):
            embed = model.sam.image_encoder(image)
            gt_low = decode_embeddings(model, embed, gt_boxes)
            gt_logits = F.interpolate(gt_low.float(), size=target.shape[-2:], mode='bilinear', align_corners=False)
            loss = criterion(gt_logits, target)['loss']
            for padding in PADDINGS:
                low = decode_embeddings(model, embed, padded_boxes(raw, padding))
                for i, gt in enumerate(batch['original_mask']):
                    predicted = mask_from_logits(low[i:i+1], gt.shape)
                    if not prompts[batch['sample_id'][i]]['detected']:
                        predicted[:] = False
                    dices[padding].append(dice_score(predicted, gt))
        total += float(loss) * len(image)
        n += len(image)
    return {'val_loss': total / n, 'val_auto_dice_000': float(np.mean(dices[0.0])),
            'val_auto_dice_008': float(np.mean(dices[0.08]))}


def train_epoch(model, records, args, optimizer, scaler, criterion, epoch, max_steps=None):
    model.train()
    loader = data_loader(records, args, train=True, epoch=epoch)
    n_steps = min(len(loader), max_steps) if max_steps else len(loader)
    optimizer.zero_grad(set_to_none=True)
    total, seen = 0.0, 0
    for step, batch in enumerate(loader):
        if step >= n_steps:
            break
        image, target = batch['image'].to(args.device), batch['mask'].to(args.device)
        boxes = jitter_boxes(batch['box'].to(args.device), max_px=args.jitter)
        group_start = (step // args.accumulation) * args.accumulation
        divisor = min(args.accumulation, n_steps - group_start)
        with amp_context(args):
            logits = model(image, boxes)
            loss = criterion(logits.float(), target)['loss']
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss; last complete checkpoint is preserved')
        scaler.scale(loss / divisor).backward()
        if (step + 1) % args.accumulation == 0 or step + 1 == n_steps:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total += float(loss.detach()) * len(image)
        seen += len(image)
        if (step + 1) % 100 == 0:
            print(f'E{epoch} train {step+1}/{n_steps} loss={total/seen:.5f}', flush=True)
    return total / seen


def optimizer_for(model, args):
    optimizer = torch.optim.AdamW(model.param_groups(args.lr_lora, args.lr_decoder, args.weight_decay))
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp and args.device.startswith('cuda'))
    return optimizer, scaler


def probe(args, partitions):
    """Real 1024px forward/backward; no MRI performance claims and no training checkpoint."""
    dev = torch.device(args.device)
    if dev.type != 'cuda':
        raise ValueError('The hardware probe requires CUDA; CPU smoke tests are separate')
    torch.cuda.reset_peak_memory_stats(dev)
    seed_everything(args.seed)
    start = time.perf_counter()
    model = load_model(args)
    optimizer, scaler = optimizer_for(model, args)
    criterion = SegmentationLoss(mode=args.loss)
    torch.cuda.synchronize(dev)
    step_start = time.perf_counter()
    try:
        loss = train_epoch(model, partitions['train'], args, optimizer, scaler, criterion,
                           epoch=0, max_steps=args.probe_steps)
        torch.cuda.synchronize(dev)
    except torch.cuda.OutOfMemoryError:
        atomic_json(args.out / 'hardware_probe.json', {'passed': False, 'reason': 'CUDA out of memory',
                    'gpu': torch.cuda.get_device_name(dev), 'batch_size': args.batch_size,
                    'gradient_checkpointing': args.gradient_checkpointing})
        sync_outputs(args)
        raise RuntimeError('Full 1024px MedSAM-LoRA does not fit this GPU/config. Do not start the full run.') from None
    duration = time.perf_counter() - step_start
    result = {'passed': True, 'gpu': torch.cuda.get_device_name(dev), 'torch': torch.__version__,
              'total_vram_gib': torch.cuda.get_device_properties(dev).total_memory / 2**30,
              'peak_allocated_gib': torch.cuda.max_memory_allocated(dev) / 2**30,
              'peak_reserved_gib': torch.cuda.max_memory_reserved(dev) / 2**30,
              'steps': args.probe_steps, 'batch_size': args.batch_size,
              'gradient_checkpointing': args.gradient_checkpointing,
              'seconds_per_train_step_including_first_step': duration / args.probe_steps,
              'train_only_epoch_estimate_minutes': duration / args.probe_steps * math.ceil(len(partitions['train']) / args.batch_size) / 60,
              'includes_model_loading_seconds': time.perf_counter() - start,
              'scope': 'Hardware feasibility only; excludes validation/evaluation and first-step timings are not a runtime guarantee',
              'probe_loss_not_an_experiment_result': loss}
    atomic_json(args.out / 'hardware_probe.json', result)
    sync_outputs(args)
    print(json.dumps(result, indent=2), flush=True)


def load_run_checkpoint(path, identity):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload.get('format_version') != 1 or payload.get('identity') != identity:
        raise ValueError('Checkpoint/data/config/code differs. Restore original setup or use a NEW output directory.')
    return payload


def best_payload(latest):
    return {'format_version': 1, 'identity': latest['identity'], 'epoch': latest['best_epoch'],
            'val_loss': latest['best_loss'], 'model_state': latest['best_state'],
            'checkpoint_kind': 'LoRA + mask decoder; resume training with loss_latest.pth'}


def train(args, partitions, prompts, identity):
    seed_everything(args.seed)
    model = load_model(args)
    optimizer, scaler = optimizer_for(model, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = SegmentationLoss(mode=args.loss)
    latest_path, best_path = args.out / 'loss_latest.pth', args.out / 'loss_best.pth'
    start_epoch, bad, best_epoch, best_loss, patience_best_loss, best_state, history = (
        1, 0, 0, float('inf'), float('inf'), None, []
    )
    if latest_path.exists():
        if args.resume == 'never':
            raise ValueError('Run already exists; choose --resume auto or a new output directory')
        ck = load_run_checkpoint(latest_path, identity)
        load_trainable(model, ck['model_state'])
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        scaler.load_state_dict(ck['scaler'])
        restore_rng(ck['rng'])
        start_epoch, bad, best_epoch = ck['epoch'] + 1, ck['bad_epochs'], ck['best_epoch']
        best_loss, best_state, history = ck['best_loss'], ck['best_state'], ck['history']
        patience_best_loss = ck.get('patience_best_loss', best_loss)
        atomic_checkpoint(best_path, best_payload(ck))
        print(f'RESUME epoch={start_epoch}; best={best_epoch}; patience={bad}/{args.patience}', flush=True)
    atomic_json(args.out / 'config.json', {'identity': identity, 'versions': versions(), 'params': model.param_counts(),
                'checkpoint_selection': 'minimum unpadded GT-box validation Dice+pixel loss',
                'padding_selection': 'automatic ViT prompts, validation mean Dice; ties choose 0%',
                'preprocessing': 'Week3 crop/CLAHE; RGB cubic resize1024; per-image minmax [0,1]; mask nearest',
                'image_encoder_embedding_cache': False})
    for epoch in range(start_epoch, args.epochs + 1):
        if bad >= args.patience:
            break
        started = time.perf_counter()
        tr_loss = train_epoch(model, partitions['train'], args, optimizer, scaler, criterion, epoch)
        va = validate(model, partitions['val'], prompts, args, criterion)
        if not math.isfinite(va['val_loss']):
            raise FloatingPointError('Nonfinite validation loss; last checkpoint is preserved')
        scheduler.step()
        improved = va['val_loss'] < best_loss
        significant = va['val_loss'] < patience_best_loss - args.min_delta
        if significant:
            patience_best_loss = va['val_loss']
            bad = 0
        else:
            bad += 1
        if improved:
            best_loss, best_epoch, best_state = va['val_loss'], epoch, model.trainable_state_dict()
        row = {'epoch': epoch, 'train_loss': tr_loss, **va, 'best_epoch': best_epoch,
               'bad_epochs': bad, 'lr_lora': optimizer.param_groups[0]['lr'],
               'seconds': time.perf_counter() - started}
        history.append(row)
        latest = {'format_version': 1, 'identity': identity, 'epoch': epoch,
                  'model_state': model.trainable_state_dict(), 'optimizer': optimizer.state_dict(),
                  'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'rng': rng_state(),
                  'best_loss': best_loss, 'patience_best_loss': patience_best_loss,
                  'best_epoch': best_epoch, 'best_state': best_state,
                  'bad_epochs': bad, 'history': history}
        atomic_checkpoint(latest_path, latest)
        if improved:
            atomic_checkpoint(best_path, best_payload(latest))
        atomic_csv(args.out / 'history.csv', history)
        sync_outputs(args)
        print(f'E{epoch}/{args.epochs} train={tr_loss:.5f} val={va["val_loss"]:.5f} '
              f'autoDice0={va["val_auto_dice_000"]:.4f} autoDice8={va["val_auto_dice_008"]:.4f} '
              f'best={best_epoch} patience={bad}/{args.patience} seconds={row["seconds"]:.0f}', flush=True)
    if best_state is None:
        raise ValueError('No complete epoch checkpoint')
    atomic_json(args.out / 'training_complete.json', {'identity': identity, 'best_epoch': best_epoch,
                'best_val_loss': best_loss, 'epochs_completed': len(history), 'early_stopped': bad >= args.patience})
    sync_outputs(args)
    print('Training complete. Next stage: evaluate.', flush=True)


@torch.no_grad()
def evaluate_rows(model, records, prompts, args, variant, split):
    model.eval()
    rows = []
    for batch in data_loader(records, args):
        raw = torch.tensor([prompts[s]['box_1024'] for s in batch['sample_id']], device=args.device)
        with amp_context(args):
            embed = model.sam.image_encoder(batch['image'].to(args.device))
            for source, boxes in (('auto', raw), ('oracle_gt', batch['box'].to(args.device))):
                for padding in PADDINGS:
                    low = decode_embeddings(model, embed, padded_boxes(boxes, padding))
                    for index, gt in enumerate(batch['original_mask']):
                        sample_id = batch['sample_id'][index]
                        predicted = mask_from_logits(low[index:index+1], gt.shape)
                        if source == 'auto' and not prompts[sample_id]['detected']:
                            predicted[:] = False
                        row = {'variant': variant, 'split': split, 'prompt': source, 'padding': padding,
                               'sample_id': sample_id, 'label': batch['label'][index],
                               'detected': prompts[sample_id]['detected'],
                               'dice': dice_score(predicted, gt), 'iou': iou_score(predicted, gt),
                               'hd95_pixels': hd95(predicted, gt), 'pred_empty': not bool(predicted.any()),
                               'intersection_pixels': int((predicted & (gt > 0)).sum()),
                               'pred_pixels': int(predicted.sum()), 'gt_pixels': int(gt.sum())}
                        rows.append(row)
        if len(rows) % 400 == 0:
            print(f'Eval {variant}/{split}: {len(rows)//4}/{len(records)}', flush=True)
    return rows


def summarize(rows):
    if not rows:
        raise ValueError('Empty evaluation group')
    result = {'n': len(rows), 'n_pred_empty': sum(r['pred_empty'] for r in rows)}
    for metric in ('dice', 'iou', 'hd95_pixels'):
        values = np.array([r[metric] for r in rows], dtype=float)
        finite = values[np.isfinite(values)]
        result[metric] = {'mean': float(finite.mean()) if len(finite) else None,
                          'sd': float(finite.std(ddof=1)) if len(finite) > 1 else None,
                          'median': float(np.median(finite)) if len(finite) else None,
                          'n_defined': len(finite)}
    return result


def select_padding(rows):
    subset = [r for r in rows if r['variant'] == 'lora' and r['split'] == 'val' and r['prompt'] == 'auto']
    groups = {p: [r for r in subset if r['padding'] == p] for p in PADDINGS}
    ids = [sorted(r['sample_id'] for r in groups[p]) for p in PADDINGS]
    if not ids[0] or ids[0] != ids[1] or len(ids[0]) != len(set(ids[0])):
        raise ValueError('Padding comparison must use identical distinct validation images')
    means = {str(p): float(np.mean([r['dice'] for r in groups[p]])) for p in PADDINGS}
    selected = 0.08 if means['0.08'] > means['0.0'] + 1e-12 else 0.0
    return {'selected_on': 'LoRA automatic-prompt validation Dice only', 'selected_padding': selected,
            'validation_mean_dice': means, 'tie_policy': '0%',
            'padding_convention': 'total width/height +8%; +4% each side; clip to image bounds'}


def evaluate(args, partitions, prompts, identity):
    completed = json.loads((args.out / 'training_complete.json').read_text(encoding='utf-8-sig'))
    if completed['identity'] != identity:
        raise ValueError('Training completion identity differs')
    best = load_run_checkpoint(args.out / 'loss_best.pth', identity)
    seed_everything(args.seed)
    model = load_model(args)
    # Fresh adapters have B=0; before loading best this is the pretrained MedSAM baseline.
    rows = evaluate_rows(model, partitions['val'], prompts, args, 'pretrained', 'val')
    base_state = model.trainable_state_dict()
    load_trainable(model, best['model_state'])
    rows += evaluate_rows(model, partitions['val'], prompts, args, 'lora', 'val')
    selection = select_padding(rows)
    selection.update(best_epoch=best['epoch'], identity=identity)
    # Freeze decision BEFORE either variant is evaluated on test.
    atomic_json(args.out / 'padding_selection.json', selection)
    sync_outputs(args)
    rows += evaluate_rows(model, partitions['test'], prompts, args, 'lora', 'test')
    load_trainable(model, base_state)
    rows += evaluate_rows(model, partitions['test'], prompts, args, 'pretrained', 'test')
    atomic_csv(args.out / 'segmentation_predictions.csv', rows)
    groups = []
    for variant in ('pretrained', 'lora'):
        for split in ('val', 'test'):
            for source in ('auto', 'oracle_gt'):
                for padding in PADDINGS:
                    sub = [r for r in rows if r['variant'] == variant and r['split'] == split
                           and r['prompt'] == source and r['padding'] == padding]
                    groups.append({'variant': variant, 'split': split, 'prompt': source, 'padding': padding,
                                   'overall': summarize(sub), 'per_class': {name: summarize([r for r in sub if r['label'] == c])
                                                                          for c, name in CLASSES.items()}})
    result = {'identity': identity, 'best_epoch': best['epoch'], 'padding_selection': selection,
              'mask_threshold_fixed': 0.5, 'hd95_unit': 'pixels in original Week3 cropped image; empty masks are undefined',
              'scope': 'Tumor-positive DS2 segmentation subset; does not measure no-tumor specificity',
              'groups': groups}
    plot_results(args.out, groups)
    atomic_json(args.out / 'evaluation_summary.json', result)
    sync_outputs(args)
    print(f'Evaluation complete. Validation-selected padding={selection["selected_padding"]:.0%}', flush=True)
    for group in groups:
        if group['split'] == 'test' and group['prompt'] == 'auto':
            overall = group['overall']
            print(f'{group["variant"]} padding={group["padding"]:.0%}: '
                  f'Dice={overall["dice"]["mean"]:.4f}, IoU={overall["iou"]["mean"]:.4f}', flush=True)


def plot_results(out, groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (out / 'history.csv').open(encoding='utf-8-sig') as file:
        history = list(csv.DictReader(file))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = [int(r['epoch']) for r in history]
    for name in ('train', 'val'):
        axes[0].plot(epochs, [float(r[f'{name}_loss']) for r in history], label=name)
    axes[0].set(xlabel='Epoch', ylabel='Dice + pixel loss')
    axes[0].legend()
    for variant, offset in (('pretrained', -0.18), ('lora', 0.18)):
        values = [next(g['overall']['dice']['mean'] for g in groups if g['variant'] == variant
                       and g['split'] == 'test' and g['prompt'] == 'auto' and g['padding'] == p) for p in PADDINGS]
        axes[1].bar(np.arange(2) + offset, values, width=0.36, label=variant)
    axes[1].set(xticks=[0, 1], xticklabels=['0%', '8%'], ylabel='Mean Dice (test, automatic prompts)', ylim=(0, 1))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / 'learning_and_padding.png', dpi=160)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('prompts', 'probe', 'train', 'evaluate'))
    p.add_argument('--root', type=Path, default=ROOT, help='Root containing prepared Week3 image/mask files')
    p.add_argument('--data', type=Path, default=Path('dataset/huy_week3'))
    p.add_argument('--out', type=Path, default=Path('runs/huy_week4'))
    p.add_argument('--sync-dir', type=Path, help='Existing Drive for desktop destination; never a Drive web URL')
    p.add_argument('--medsam', type=Path, default=Path('checkpoints/medsam_vit_b.pth'))
    p.add_argument('--vit-checkpoint', type=Path)
    p.add_argument('--vit-threshold', type=Path)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--accumulation', type=int, default=8)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--min-delta', type=float, default=1e-4)
    p.add_argument('--lr-lora', type=float, default=1e-4)
    p.add_argument('--lr-decoder', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--jitter', type=float, default=10.0)
    p.add_argument('--loss', choices=('focal', 'bce'), default='focal')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--gradient-checkpointing', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--resume', choices=('auto', 'never'), default='auto')
    p.add_argument('--probe-steps', type=int, default=8)
    args = p.parse_args(argv)
    if min(args.batch_size, args.accumulation, args.epochs, args.patience, args.probe_steps) < 1 or args.workers < 0:
        p.error('batch/accumulation/epochs/patience/probe-steps must be positive; workers >= 0')
    if min(args.lr_lora, args.lr_decoder) <= 0 or min(args.min_delta, args.jitter, args.weight_decay) < 0:
        p.error('learning rates must be positive; min_delta/jitter/weight_decay >= 0')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('CUDA is unavailable. Select the GPU environment first.')
    args.root, args.out, args.medsam = args.root.resolve(), args.out.resolve(), args.medsam.resolve()
    args.data = args.data if args.data.is_absolute() else args.root / args.data
    if args.sync_dir is not None:
        args.sync_dir = args.sync_dir.resolve()
        if not args.sync_dir.parent.is_dir():
            p.error('Drive parent directory does not exist; check the mounted account/path')
        if args.sync_dir == args.out:
            p.error('--sync-dir must differ from --out')
    args.out.mkdir(parents=True, exist_ok=True)
    partitions, manifest = load_split(args.root, args.data)
    print(f'DS2 masks: train={len(partitions["train"])} val={len(partitions["val"])} test={len(partitions["test"])}', flush=True)
    if args.stage == 'prompts':
        if args.vit_checkpoint is None or args.vit_threshold is None:
            p.error('prompts requires --vit-checkpoint and --vit-threshold from Week 3 DS2')
        export_prompts(args, partitions, manifest)
    elif args.stage == 'probe':
        probe(args, partitions)
    else:
        prompts, prompt_hash = read_prompts(args, partitions, manifest)
        identity = run_identity(args, manifest, prompt_hash)
        if args.stage == 'train':
            train(args, partitions, prompts, identity)
        else:
            evaluate(args, partitions, prompts, identity)


if __name__ == '__main__':
    main()
