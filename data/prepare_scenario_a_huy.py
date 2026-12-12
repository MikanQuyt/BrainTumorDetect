"""Prepare source partitions for Huy's Week 6 joint-training experiment."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from data.ds3_index import ds3_classification_items
from data.skull_crop import apply_clahe, read_image, skull_crop_box
from experiments.vit_data import collect_samples

REPO = Path(__file__).resolve().parents[1]
SIDE = 48
MAX_HAMMING = 10
MIN_CORRELATION = 0.965


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount_u64(arr: np.ndarray) -> np.ndarray:
    """Hamming weight for uint64 arrays compatible with both NumPy 1.x and NumPy 2.x."""
    u64 = np.ascontiguousarray(arr, dtype=np.uint64)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(u64)
    return _POPCOUNT_LUT[u64.view(np.uint8)].reshape(*u64.shape, 8).sum(axis=-1, dtype=np.uint16)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def summaries(records):
    return [
        {"dataset": d, "subset": s, "source": src, "tumor": positive, "n": n}
        for (d, s, src, positive), n in sorted(
            Counter((r["dataset"], r["split"], r["source"], int(r["label"] > 0)) for r in records).items()
        )
    ]


def fingerprint(gray):
    small = cv2.resize(gray, (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].ravel()[1:]
    bits = int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")
    vector = small.ravel() - small.mean()
    vector /= max(np.linalg.norm(vector), 1e-8)
    return bits, vector


def prepare_image(path, image_size, audit=False):
    image = read_image(path)
    if image is None:
        raise ValueError(f"Unreadable MRI: {path}")
    x0, y0, x1, y1 = skull_crop_box(image)[0]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    crop = gray[y0:y1, x0:x1]
    processed = cv2.resize(apply_clahe(crop), (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    if not audit:
        return processed
    digest = hashlib.sha256(f"{gray.shape}:".encode() + gray.tobytes()).hexdigest()
    views = [fingerprint(view) for view in (gray, crop, crop[:, ::-1])]
    return processed, digest, views


def catalog(ds2_root, ds2_annotations, brisc_root, brisc_annotations):
    rows, paths = [], []
    for record in load_json(ds2_annotations):
        if record["split"] in ("train", "val"):
            path = record["source_image"]
            rows.append(dict(sample_id=path, dataset="indk214", split=record["split"],
                             source=record["source"], label=int(record["sub_class_label"])))
            paths.append(ds2_root / path)

    items, bad = ds3_classification_items(brisc_root)
    if len(items) != 6000 or bad:
        raise ValueError(f"Expected 6,000 BRISC classification images; found {len(items)}, malformed={len(bad)}")
    by_stem = {item["stem"]: item for item in items}
    if len(by_stem) != len(items):
        raise ValueError("BRISC image stems must be unique")
    patient_split = {}
    for record in load_json(brisc_annotations):
        stem = Path(record["img_path"]).stem
        split = record["split"]
        patient = record["patient_id"]
        if not patient or patient_split.setdefault(patient, split) != split:
            raise ValueError(f"BRISC patient group crosses splits: {patient}")
        if split not in ("train", "val"):
            continue
        item = by_stem[stem]
        label = int(record["sub_class_label"])
        if item["label"] != label or hashlib.sha256(item["img"].read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"BRISC archive and project metadata differ: {item['img']}")
        rows.append(dict(sample_id=item["img"].relative_to(brisc_root).as_posix(),
                         dataset="brisc2025", split=split, source=record["source"], label=label))
        paths.append(item["img"])
    counts = Counter((r["dataset"], r["split"]) for r in rows)
    if counts != {("indk214", "train"): 6461, ("indk214", "val"): 1393,
                  ("brisc2025", "train"): 4200, ("brisc2025", "val"): 900}:
        raise ValueError(f"Unexpected project source partitions: {counts}")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate source sample ID")
    return rows, paths


def compare_images(left, right, hashes, vectors, digests):
    """One reproducible match per excluded input. Leave all right-side rows intact."""
    matches = {}
    by_digest = {digests[i]: i for i in right}
    for i in left:
        j = by_digest.get(digests[i])
        if j is not None:
            matches[i] = (j, "exact_pixels", 0, 1.0)

    for left_view, right_view, method in [
        (0, 0, "raw_phash_correlation"), (1, 1, "crop_phash_correlation"),
        (1, 2, "mirrored_crop_phash_correlation"),
    ]:
        remaining = np.asarray([i for i in left if i not in matches], dtype=int)
        if len(remaining) == 0 or len(right) == 0:
            continue
        for block in np.array_split(remaining, max(1, (len(remaining) + 127) // 128)):
            distance = _popcount_u64(hashes[block, left_view, None] ^ hashes[right, right_view][None, :])
            aa, bb = np.nonzero(distance <= MAX_HAMMING)
            for a, b in zip(aa, bb):
                i, j = int(block[a]), int(right[b])
                if i in matches:
                    continue
                corr = float(np.dot(vectors[i, left_view], vectors[j, right_view]))
                if corr >= MIN_CORRELATION:
                    matches[i] = (j, method, int(distance[a, b]), corr)
    return matches


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    rows, paths = catalog(args.indk_root, args.indk_annotations, args.brisc_root, args.brisc_annotations)
    num_source = len(rows)
    target, _ = collect_samples("ds1", args.navoneel_root)
    target_paths = [sample.path for sample in target]
    names = [row["sample_id"] for row in rows] + [path.relative_to(args.navoneel_root).as_posix() for path in target_paths]
    total = len(names)
    hashes = np.empty((total, 3), dtype=np.uint64)
    vectors = np.empty((total, 3, SIDE * SIDE), dtype=np.float32)
    digests = []
    cache = np.lib.format.open_memmap(args.out / "source_images.npy", mode="w+", dtype=np.uint8,
                                      shape=(num_source, args.image_size, args.image_size))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (image, digest, views) in enumerate(pool.map(
                lambda path: prepare_image(path, args.image_size, audit=True), paths + target_paths)):
            if i < num_source:
                cache[i] = image
            digests.append(digest)
            hashes[i] = [view[0] for view in views]
            vectors[i] = [view[1] for view in views]
            if (i + 1) % 2000 == 0 or i + 1 == total:
                print(f"Prepared pixels and fingerprints: {i+1}/{total}", flush=True)
    cache.flush()
    del cache

    exclusions = []
    known_paths = load_json(args.team_audit)["recommended_exclude_from_scenario_a_train"]
    known = [Path(path).stem.casefold() for path in known_paths]
    target_matches = compare_images(range(num_source), np.arange(num_source, total), hashes, vectors, digests)
    for i, row in enumerate(rows):
        name = Path(row["sample_id"]).stem.casefold()
        if row["dataset"] == "indk214" and any(stem.endswith("_" + name) for stem in known):
            target_matches.setdefault(i, (None, "team_scenario_a_audit", None, None))

    def mark(i, match, reason):
        j, method, distance, corr = match
        row = rows[i]
        exclusions.append(dict(sample_id=row["sample_id"], dataset=row["dataset"], subset=row["split"],
                               reason=reason, match=names[j] if j is not None else "",
                               method=method, hamming_distance=distance, correlation=corr))

    for i, match in sorted(target_matches.items()):
        mark(i, match, "target_overlap")
    val = np.asarray([i for i, row in enumerate(rows) if row["split"] == "val" and i not in target_matches], dtype=int)
    train = [i for i, row in enumerate(rows) if row["split"] == "train" and i not in target_matches]
    source_matches = compare_images(train, val, hashes, vectors, digests)
    for i, match in sorted(source_matches.items()):
        mark(i, match, "source_train_overlaps_source_val")
    for i, row in enumerate(rows):
        row["keep"] = i not in target_matches and i not in source_matches

    fields = ["sample_id", "dataset", "subset", "reason", "match", "method", "hamming_distance", "correlation"]
    excl_path = args.out / "exclusions.csv"
    excl_tmp = excl_path.with_suffix(".csv.tmp")
    with excl_tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(exclusions)
    excl_tmp.replace(excl_path)
    write_json(args.out / "source_manifest.json", rows)
    summary = dict(image_size=args.image_size, input="skull crop + grayscale CLAHE + resize",
                   source_before=summaries(rows), source_after=summaries([r for r in rows if r["keep"]]),
                   navoneel_fingerprints_compared=len(target),
                   excluded_target_overlap=dict(Counter(match[1] for match in target_matches.values())),
                   excluded_train_validation_overlap=dict(Counter(match[1] for match in source_matches.values())),
                   method=dict(max_phash_hamming=MAX_HAMMING, min_correlation=MIN_CORRELATION,
                               includes_raw_crop_mirror=True, includes_team_dhash_exclusion=True),
                   annotation_files={
                       name: hashlib.sha256(path.read_bytes()).hexdigest()
                       for name, path in (("indk214", args.indk_annotations), ("brisc2025", args.brisc_annotations),
                                          ("team_audit", args.team_audit))
                   })
    write_json(args.out / "source_audit.json", summary)
    print(f"Sources retained={sum(row['keep'] for row in rows)}/{len(rows)}; "
          f"target overlap={len(target_matches)}; train/val overlap={len(source_matches)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indk-root", type=Path, required=True, help="Root containing dataset/indk214")
    parser.add_argument("--indk-annotations", type=Path, required=True, help="Huy's Week 3 DS2 annotations")
    parser.add_argument("--brisc-root", type=Path, required=True, help="Root containing dataset/brisc2025")
    parser.add_argument("--brisc-annotations", type=Path, default=REPO / "dataset/ds3_annotations.json")
    parser.add_argument("--team-audit", type=Path, default=REPO / "reports/tuan6/scenario_a_dedup_audit.json")
    parser.add_argument("--navoneel-root", type=Path, required=True, help="Folder containing the yes/ and no/ folders")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=4)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
