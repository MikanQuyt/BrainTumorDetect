"""Rasterize the Week 5 Navoneel reference polygons on the original image grid."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from data.medsam_huy_week4 import file_digest
from data.skull_crop import read_image, write_png


def rasterize_reference(root: Path, annotations: Path, out: Path) -> None:
    packet = json.loads(annotations.read_text(encoding="utf-8"))
    records = packet["images"]
    if (len(records) != 40 or len({row["sample_id"] for row in records}) != 40
            or len({row["slot"] for row in records}) != 40
            or Counter(row["fold"] for row in records) != {fold: 8 for fold in range(1, 6)}):
        raise ValueError("Expected 40 distinct images & slots, eight from each Week 3 test fold")

    pairs = []
    for row in records:
        sample_id = row["sample_id"]
        source = root / sample_id
        if file_digest(source) != row["source_sha256"]:
            raise ValueError(f"Input bytes differ from the annotated image: {source}")
        image = read_image(source)
        height, width = row["height"], row["width"]
        if image is None or image.shape[:2] != (height, width):
            raise ValueError(f"Wrong image grid: {source}")

        mask = np.zeros((height, width), dtype=np.uint8)
        scale = np.array([width - 1, height - 1]) / 100.0
        for polygon in row["polygons_percent_xy"]:
            points = np.asarray(polygon, dtype=np.float64)
            if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
                    or not np.isfinite(points).all() or (points < 0).any() or (points > 100).any()):
                raise ValueError(f"Invalid reference polygon: {sample_id}")
            vertices = np.rint(points * scale).astype(np.int32)
            if cv2.contourArea(vertices) <= 0:
                raise ValueError(f"Degenerate reference polygon: {sample_id}")
            cv2.fillPoly(mask, [vertices], color=255)

        if not mask.any():
            raise ValueError(f"Empty mask on a tumor-labeled image: {sample_id}")
        name = f"{row['slot']:02d}_{source.name}.png"
        mask_path = out / "masks" / name
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        write_png(mask_path, mask)
        pairs.append({"sample_id": sample_id, "mask_path": f"masks/{name}"})

    with (out / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "mask_path"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Root containing dataset/navoneel")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rasterize_reference(args.root, args.annotations, args.out)
    print("Wrote 40 reference masks and their manifest")


if __name__ == "__main__":
    main()
