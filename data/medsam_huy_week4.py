"""DS2 segmentation subset of Huy's verified Week 3 split; no new random split."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from data.prepare_huy_week3 import validate_split
from data.unified_dataset import _read
from models.vit_lora import pad_normalized_boxes


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_split(data_root, prepared):
    data_root, prepared = Path(data_root), Path(prepared)
    records = json.loads((prepared / 'ds2_annotations.json').read_text(encoding='utf-8'))
    plans = json.loads((prepared / 'splits.json').read_text(encoding='utf-8'))['ds2']
    if len(plans) != 1:
        raise ValueError('Expected one verified DS2 split')
    validate_split(records, plans[0])
    partitions = {part: [records[i] for i in plans[0][part]
                         if records[i].get('has_mask') and records[i].get('mask_path')]
                  for part in ('train', 'val', 'test')}
    counts = {part: len(rows) for part, rows in partitions.items()}
    if counts != {'train': 1534, 'val': 329, 'test': 329}:
        raise ValueError(f'DS2 segmentation split differs from Week 3: {counts}')
    files = hashlib.sha256()
    for record in records:
        if not record.get('has_mask'):
            continue
        if int(record['has_tumor']) != 1:
            raise ValueError('Expected tumor-positive, annotated segmentation pairs')
        for key in ('img_path', 'mask_path'):
            path = data_root / record[key]
            if not path.is_file():
                raise FileNotFoundError(path)
            files.update(record[key].encode())
            files.update(bytes.fromhex(file_digest(path)))
    manifest = {'dataset': 'indk214', 'split_counts': counts,
                'records_sha256': json_digest(records),
                'split_sha256': json_digest(plans[0]), 'segmentation_files_sha256': files.hexdigest(),
                # JSON object keys are strings: keep in-memory/cache/checkpoint identities identical.
                'classes': {part: dict(Counter(str(r['sub_class_label']) for r in rows))
                            for part, rows in partitions.items()},
                'scope': '2192 mask pairs; classification-only images are not segmentation targets'}
    return partitions, manifest


def read_rgb(path):
    image = _read(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Unreadable MRI: {path}')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def mask_box(mask, size=1024):
    ys, xs = np.where(mask > 0)
    if not len(xs):
        raise ValueError('Tumor-positive sample has an empty mask')
    h, w = mask.shape
    return torch.tensor([xs.min() / w, ys.min() / h,
                         (xs.max() + 1) / w, (ys.max() + 1) / h], dtype=torch.float32) * size


def padded_boxes(boxes, ratio, size=1024):
    if ratio not in (0.0, 0.08):
        raise ValueError('This experiment compares only padding 0% and 8%')
    if (not torch.isfinite(boxes).all() or ((boxes[..., 2:] - boxes[..., :2]) <= 0).any()
            or (boxes < 0).any() or (boxes > size).any()):
        raise ValueError('Invalid unpadded prompt box')
    # Existing repo convention: total width/height +8%, i.e. +4% on each edge.
    return pad_normalized_boxes(boxes / size, padding_ratio=ratio) * size


class HuyMedSAMDataset(Dataset):
    def __init__(self, records, root, train=False, seed=42):
        self.records, self.root = list(records), Path(root)
        self.train, self.seed, self.epoch = train, seed, 0

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = read_rgb(self.root / record['img_path'])
        mask = _read(self.root / record['mask_path'], cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != image.shape[:2]:
            raise ValueError(f'Mismatched image/mask: {record["sample_id"]}')
        mask = (mask > 127).astype(np.uint8)
        if self.train:
            # Seed per sample/epoch, independent of worker scheduling; preserve mask pixels.
            rng = np.random.default_rng([self.seed, self.epoch, index])
            if rng.random() < 0.5:
                image, mask = image[:, ::-1], mask[:, ::-1]
            if rng.random() < 0.5:
                image, mask = image[::-1], mask[::-1]
            k = int(rng.integers(4))
            image, mask = np.rot90(image, k), np.rot90(mask, k)
        box = mask_box(mask)
        image = cv2.resize(np.ascontiguousarray(image), (1024, 1024), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        image = (image - image.min()) / max(float(image.max() - image.min()), 1e-8)
        target = cv2.resize(np.ascontiguousarray(mask), (1024, 1024), interpolation=cv2.INTER_NEAREST)
        return {'image': torch.from_numpy(image.transpose(2, 0, 1).copy()),
                'mask': torch.from_numpy(target.copy()).float().unsqueeze(0), 'box': box,
                'original_mask': np.ascontiguousarray(mask),
                'sample_id': record['sample_id'], 'label': int(record['sub_class_label'])}


def collate_segmentation(samples):
    result = {key: torch.stack([sample[key] for sample in samples]) for key in ('image', 'mask', 'box')}
    for key in ('original_mask', 'sample_id', 'label'):
        result[key] = [sample[key] for sample in samples]
    return result
