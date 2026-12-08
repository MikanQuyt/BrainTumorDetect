"""Score the saved Week 5 Navoneel masks on an independent, specified 40-image subset."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from data.medsam_huy_week4 import file_digest
from engine.eval_huy_week5 import mask_scores, masks_at, read_truth, segmentation_summary
from engine.train_vit_lora_huy import atomic_csv, atomic_json


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def score(run, manifest, out):
    predictions_file = run / "ds1_predictions.csv"
    predictions = read_csv(predictions_file)
    by_id = {row["sample_id"]: row for row in predictions}
    if len(predictions) != 253 or len(by_id) != 253:
        raise ValueError("Expected all 253 unique out-of-fold Navoneel predictions")
    subset = read_csv(manifest)
    ids = {row["sample_id"] for row in subset}
    if len(subset) != 40 or len(ids) != 40 or not ids <= by_id.keys():
        raise ValueError("Expected 40 distinct sample_id values from ds1_predictions.csv")

    rows = []
    references = set()
    for item in subset:
        sample_id = item["sample_id"]
        ref_path = (manifest.parent / item["mask_path"]).resolve()
        if ref_path in references or ref_path.is_relative_to((run / "masks").resolve()):
            raise ValueError(f"Each sample needs a separate reference file outside the predictions: {ref_path}")
        references.add(ref_path)
        row = by_id[sample_id]
        positive = bool(int(row["true_tumor"]))
        shape = (int(row["height"]), int(row["width"]))
        gt = read_truth(ref_path, shape, positive=positive)
        paths = masks_at(run, sample_id)
        saved = {
            kind: read_truth(path, shape, positive=bool(int(row[f"{kind}_pixels"])))
            for kind, path in paths.items()
        }
        for kind, mask in saved.items():
            if int(mask.sum()) != int(row[f"{kind}_pixels"]):
                raise ValueError(f"Stored mask area differs from prediction CSV: {sample_id}, {kind}")
        rows.append({
            "sample_id": sample_id, "fold": int(row["fold"]), "true_tumor": int(positive),
            "early_exit": int(row["early_exit"]), "pred_tumor": int(row["pred_tumor"]),
            "final_pixels": int(row["final_pixels"]), "reference_sha256": file_digest(ref_path),
            **mask_scores(saved["raw"], saved["final"], gt),
        })

    summary = {
        "manifest_sha256": file_digest(manifest),
        "predictions_sha256": file_digest(predictions_file),
        "all_40": segmentation_summary(rows),
        "tumor_positive": segmentation_summary([r for r in rows if r["true_tumor"]]),
        "tumor_negative": segmentation_summary([r for r in rows if not r["true_tumor"]]),
        "aggregation": "unweighted per-image mean; empty vs empty = 1, empty vs nonempty = 0",
    }
    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(out / "ds1_gold40_predictions.csv", rows)
    atomic_json(out / "ds1_gold40_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Complete end-to-end output")
    parser.add_argument("--manifest", type=Path, required=True, help="CSV with sample_id,mask_path")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = score(args.run, args.manifest, args.out)
    mask = summary["all_40"]
    print(f"n={mask['n']} | Dice={mask['dice_final']['mean']:.4f} | IoU={mask['iou_final']['mean']:.4f}")


if __name__ == "__main__":
    main()
