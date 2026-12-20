#!/usr/bin/env python3
"""Build manifest from paired image/mask files and event-to-split CSV."""
import argparse
import csv
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tiles", required=True, help="Directory with images/ and masks/ subdirectories")
    p.add_argument("--events", required=True, help="CSV columns: tile,event,split")
    p.add_argument("--output", required=True)
    a = p.parse_args(); root = Path(a.tiles)
    with open(a.events, newline="") as f: events = list(csv.DictReader(f))
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "mask", "event", "split"]); w.writeheader()
        for row in events:
            stem = row["tile"]
            image = Path("images") / (stem + ".tif"); mask = Path("masks") / (stem + ".tif")
            if not (root / image).exists() or not (root / mask).exists(): raise FileNotFoundError(stem)
            w.writerow({"image": str(image), "mask": str(mask), "event": row["event"], "split": row["split"]})


if __name__ == "__main__": main()
