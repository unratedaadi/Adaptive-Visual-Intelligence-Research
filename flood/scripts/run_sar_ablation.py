#!/usr/bin/env python3
"""Train and evaluate VV, VH, and VV+VH U-Net ablations."""
import argparse
import json
from pathlib import Path

import yaml

from floodscope.training.engine import train, evaluate_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/unet.yaml")
    parser.add_argument("--output", default="outputs/sar_ablation")
    args = parser.parse_args()
    base = yaml.safe_load(Path(args.config).read_text())
    summary = {}
    for name, bands in {"vv": [1], "vh": [2], "vv_vh": [1, 2]}.items():
        cfg = dict(base, band_indices=bands, in_channels=len(bands),
                   output_dir=str(Path(args.output) / name))
        cfg_path = Path(args.output) / f"{name}.yaml"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        checkpoint = train(cfg_path)
        evaluation = {"manifest": cfg["manifest"], "checkpoint": str(checkpoint),
                      "output_dir": str(Path(args.output) / name / "test"),
                      "split": "test", "device": cfg.get("device", "auto"),
                      "batch_size": cfg.get("batch_size", 8), "band_indices": bands,
                      "ignore_index": cfg.get("ignore_index", 255)}
        eval_path = Path(args.output) / f"{name}_evaluate.yaml"
        eval_path.write_text(yaml.safe_dump(evaluation))
        summary[name] = evaluate_config(eval_path)
    (Path(args.output) / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
