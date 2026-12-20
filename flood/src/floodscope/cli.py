from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from floodscope.data.dataset import FloodTileDataset
from floodscope.data.validate import validate_manifest
from floodscope.data.dataset import normalize_image
from floodscope.training.engine import build_model, choose_device, evaluate_config, load_config, train
from floodscope.training.fewshot import run_fewshot
from floodscope.geo.area import write_prediction, write_float_raster
from floodscope.training.uncertainty import mc_dropout


def inspect(path: str) -> None:
    import rasterio
    p = Path(path)
    if p.is_dir():
        files = list(p.glob("*.tif")); print(f"GeoTIFF files: {len(files)}"); return
    with p.open(newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"Manifest rows: {len(rows)}")
    for split in sorted({r["split"] for r in rows}):
        subset = [r for r in rows if r["split"] == split]
        print(f"{split}: {len(subset)} tiles, {len({r['event'] for r in subset})} events")
    for row in rows[:20]:
        with rasterio.open(p.parent / row["image"]) as ds:
            print(row["event"], row["split"], ds.count, ds.width, ds.height, ds.crs)


def main() -> None:
    parser = argparse.ArgumentParser(prog="floodscope")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate", "fewshot"):
        s = sub.add_parser(name); s.add_argument("config")
    s = sub.add_parser("inspect"); s.add_argument("path")
    s = sub.add_parser("validate"); s.add_argument("manifest")
    s = sub.add_parser("predict"); s.add_argument("--checkpoint", required=True); s.add_argument("--image", required=True); s.add_argument("--output", required=True)
    s.add_argument("--confidence-output"); s.add_argument("--uncertainty-output")
    args = parser.parse_args()
    if args.command == "train": print(train(args.config))
    elif args.command == "evaluate": print(evaluate_config(args.config))
    elif args.command == "fewshot": print(run_fewshot(args.config))
    elif args.command == "inspect": inspect(args.path)
    elif args.command == "validate":
        issues = validate_manifest(args.manifest)
        if issues:
            print("\n".join(issues)); raise SystemExit(1)
        print("Manifest valid: grids, labels, and event splits checked")
    else:
        import rasterio
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False); cfg = ckpt["config"]
        model = build_model(cfg); model.load_state_dict(ckpt["state_dict"]); device = choose_device(cfg.get("device", "auto")); model.to(device).eval()
        with rasterio.open(args.image) as ds:
            raw = ds.read(cfg.get("band_indices", [1, 2])).astype("float32")
            x = torch.from_numpy(normalize_image(raw, ds.dataset_mask() > 0, cfg.get("normalization", "identity"))).unsqueeze(0)
        probs, uncertainty = mc_dropout(model, x.to(device), passes=cfg.get("uncertainty_passes", 20))
        pred = probs.argmax(1)[0].cpu().numpy().astype("uint8")
        write_prediction(args.output, pred, args.image)
        if args.confidence_output: write_float_raster(args.confidence_output, probs[0, 1].cpu().numpy(), args.image)
        if args.uncertainty_output: write_float_raster(args.uncertainty_output, uncertainty[0, 0].cpu().numpy(), args.image)
        print(args.output)


if __name__ == "__main__":
    main()
