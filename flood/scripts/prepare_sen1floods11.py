#!/usr/bin/env python3
"""Inspect and convert Sen1Floods11 hand chips to FloodScope paired tiles."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio


def chip_key(path: Path, suffix: str) -> str:
    stem = path.stem
    ending = f"_{suffix}"
    if not stem.endswith(ending):
        raise ValueError(f"Unexpected layer filename: {path.name}; expected suffix {ending}")
    return stem[:-len(ending)]


def load_event_splits(path: Path) -> dict[str, str]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    mapping = {r["event"]: r["split"] for r in rows}
    if len(mapping) != len(rows):
        raise ValueError("Duplicate events in event split file")
    if not set(mapping.values()).issubset({"train", "validation", "test"}):
        raise ValueError("Split values must be train, validation, or test")
    return mapping


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw/sen1floods11")
    parser.add_argument("--event-splits",
                        help="CSV columns event,split; hold out whole country/event prefixes")
    parser.add_argument("--write-split-template",
                        help="Write event,split template based on source chip prefixes and exit")
    parser.add_argument("--output", default="data/processed")
    args = parser.parse_args()
    root = Path(args.raw)
    hand = root / "data/flood_events/HandLabeled"
    inputs = {name: hand / name for name in ("S1Hand", "LabelHand", "JRCWaterHand")}
    if args.write_split_template:
        s1dir = inputs["S1Hand"]
        if not s1dir.exists(): raise FileNotFoundError(s1dir)
        events = sorted({chip_key(p, "S1Hand").rsplit("_", 1)[0] for p in s1dir.glob("*.tif")})
        target = Path(args.write_split_template); target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", newline="") as f:
            writer = csv.writer(f); writer.writerow(["event", "split"])
            writer.writerows((event, "") for event in events)
        print(f"Fill in complete-event train/validation/test assignments in {target}")
        return
    if not args.event_splits:
        parser.error("provide --event-splits or --write-split-template")
    splits = load_event_splits(Path(args.event_splits))
    layers = {}
    for name, directory in inputs.items():
        if not directory.exists():
            raise FileNotFoundError(directory)
        suffix = name
        layers[name] = {chip_key(p, suffix): p for p in directory.glob("*.tif")}
    common_keys = set.intersection(*(set(x) for x in layers.values()))
    if not common_keys:
        raise ValueError("No matching S1Hand/LabelHand/JRCWaterHand chips")
    missing = {name: sorted(set(layers["S1Hand"]) - set(items))[:5]
               for name, items in layers.items() if set(layers["S1Hand"]) != set(items)}
    if missing:
        raise ValueError(f"Layer file sets do not match; examples: {missing}")
    output = Path(args.output)
    images, masks = output / "images", output / "masks"
    images.mkdir(parents=True, exist_ok=True); masks.mkdir(parents=True, exist_ok=True)
    counts = Counter(); event_rows = []; inspections = []
    for key in sorted(common_keys):
        event = key.rsplit("_", 1)[0]
        if event not in splits:
            raise ValueError(f"No split assignment for event {event!r}; add it to {args.event_splits}")
        with rasterio.open(layers["S1Hand"][key]) as s1, \
             rasterio.open(layers["LabelHand"][key]) as labels, \
             rasterio.open(layers["JRCWaterHand"][key]) as jrc:
            if s1.count < 2 or labels.count != 1 or jrc.count != 1:
                raise ValueError(f"Unexpected band count for chip {key}")
            grid = (s1.width, s1.height, s1.transform, s1.crs)
            if grid != (labels.width, labels.height, labels.transform, labels.crs) or \
               grid != (jrc.width, jrc.height, jrc.transform, jrc.crs):
                raise ValueError(f"Misaligned image/label/JRC grid for {key}")
            x = s1.read([1, 2]).astype(np.float32)
            label = labels.read(1)
            permanent = jrc.read(1)
            valid_image = (s1.dataset_mask() > 0) & np.isfinite(x).all(axis=0)
            valid_label = (labels.dataset_mask() > 0) & np.isin(label, [0, 1])
            valid_jrc = (jrc.dataset_mask() > 0) & np.isin(permanent, [0, 1])
            y = np.full(label.shape, 255, dtype=np.uint8)
            y[valid_label & (label == 0)] = 0
            known_water = valid_label & (label == 1) & valid_jrc
            y[known_water & (permanent == 0)] = 1  # surface water not in JRC permanent layer
            y[known_water & (permanent == 1)] = 2  # permanent-water false-positive class
            y[~valid_image] = 255
            x[:, ~valid_image] = 0.0
            counts.update({str(v): int((y == v).sum()) for v in (0, 1, 2, 255)})
            inspections.append({"tile": key, "event": event, "width": s1.width, "height": s1.height,
                "crs": str(s1.crs), "label_values": ";".join(map(str, sorted(np.unique(label).tolist()))),
                "jrc_values": ";".join(map(str, sorted(np.unique(permanent).tolist()))),
                "valid_pixels": int((y != 255).sum()), "flood_pixels": int((y == 1).sum()),
                "permanent_pixels": int((y == 2).sum()), "ignored_pixels": int((y == 255).sum())})
            image_path = images / f"{key}.tif"; mask_path = masks / f"{key}.tif"
            image_profile = s1.profile.copy(); image_profile.update(count=2, dtype="float32", nodata=None, compress="deflate")
            with rasterio.open(image_path, "w", **image_profile) as dst:
                dst.write(x)
                dst.set_band_description(1, "VV_dB"); dst.set_band_description(2, "VH_dB")
            mask_profile = labels.profile.copy(); mask_profile.update(count=1, dtype="uint8", nodata=255, compress="deflate")
            with rasterio.open(mask_path, "w", **mask_profile) as dst: dst.write(y, 1)
            event_rows.append({"tile": key, "event": event, "split": splits[event]})
    with (output / "events.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tile", "event", "split"]); writer.writeheader(); writer.writerows(event_rows)
    with (output / "inspection.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(inspections[0])); writer.writeheader(); writer.writerows(inspections)
    (output / "label_counts.csv").write_text("class,pixels\n" + "\n".join(f"{k},{v}" for k, v in sorted(counts.items())) + "\n")
    print(f"Prepared {len(event_rows)} aligned chips in {output}; pixel counts: {dict(counts)}")


if __name__ == "__main__":
    main()
