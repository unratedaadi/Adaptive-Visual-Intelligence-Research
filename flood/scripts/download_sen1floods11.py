#!/usr/bin/env python3
"""Download only Sen1Floods11 v1.1 hand-labelled SAR, masks, JRC, and splits."""
import argparse
import shutil
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/raw/sen1floods11")
    parser.add_argument("--bucket", default="gs://sen1floods11/v1.1")
    args = parser.parse_args()
    if not shutil.which("gsutil"):
        raise SystemExit("gsutil is required. Install Google Cloud CLI, then rerun this command.")
    root = Path(args.output)
    sources = {
        "data/flood_events/HandLabeled/S1Hand": "data/flood_events/HandLabeled/S1Hand",
        "data/flood_events/HandLabeled/LabelHand": "data/flood_events/HandLabeled/LabelHand",
        "data/flood_events/HandLabeled/JRCWaterHand": "data/flood_events/HandLabeled/JRCWaterHand",
        "splits/flood_handlabeled": "splits/flood_handlabeled",
    }
    for remote, local in sources.items():
        target = root / local
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gsutil", "-m", "rsync", "-r", f"{args.bucket}/{remote}", str(target)], check=True)
    metadata = root / "Sen1Floods11_Metadata.geojson"
    subprocess.run(["gsutil", "cp", f"{args.bucket}/Sen1Floods11_Metadata.geojson", str(metadata)], check=True)
    print(f"Downloaded the hand-labelled SAR subset under {root}")


if __name__ == "__main__":
    main()
