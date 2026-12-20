from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path



def validate_manifest(path: str | Path) -> list[str]:
    manifest = Path(path).resolve()
    errors: list[str] = []
    with manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    required = {"image", "mask", "event", "split"}
    if not rows:
        return ["Manifest has no data rows"]
    if not required.issubset(rows[0]):
        return [f"Missing manifest columns: {sorted(required - set(rows[0]))}"]
    event_splits: dict[str, set[str]] = defaultdict(set)
    for i, row in enumerate(rows, 2):
        event_splits[row["event"]].add(row["split"])
        image = Path(row["image"]); mask = Path(row["mask"])
        image = image if image.is_absolute() else manifest.parent / image
        mask = mask if mask.is_absolute() else manifest.parent / mask
        try:
            import rasterio
            with rasterio.open(image) as src, rasterio.open(mask) as lab:
                if src.count < 2: errors.append(f"row {i}: image requires >=2 bands")
                if lab.count != 1: errors.append(f"row {i}: mask requires one band")
                if (src.width, src.height, src.transform, src.crs) != (lab.width, lab.height, lab.transform, lab.crs):
                    errors.append(f"row {i}: image/mask grid or CRS mismatch")
                values = set(lab.read(1).ravel().tolist())
                if not values.issubset({0, 1, 2, 255}):
                    errors.append(f"row {i}: labels outside expected values 0,1,2,255: {sorted(values)[:8]}")
        except Exception as exc:
            errors.append(f"row {i}: cannot read image/mask ({exc})")
    for event, splits in event_splits.items():
        if len(splits) > 1:
            errors.append(f"event leakage: {event} occurs in splits {sorted(splits)}")
    return errors
