# FloodScope AI

Research toolkit for flood extent segmentation from Sentinel-1 SAR, with event-level evaluation and few-shot adaptation. The research contribution is the evaluation of prototype-based and lightweight fine-tuning strategies on geographically held-out events.

## Status

This repository provides the complete project structure and executable baseline workflow. It does **not** include Sen1Floods11 imagery, trained weights, or claimed benchmark results. Dataset access, preprocessing choices, and experiments must be recorded for any scientific report.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[app,geo,dev]'
floodscope inspect data/tiles
floodscope train configs/unet.yaml
floodscope evaluate configs/evaluate.yaml
```

Use a manifest CSV with columns `image,mask,event,split`; paths are relative to the manifest. Images are aligned multi-band GeoTIFFs (VV,VH by default); masks are single-band GeoTIFFs with `0=background`, `1=flood`, optional `2=permanent water`, and `255=ignore`. Keep every tile from a held-out event out of source training. The included sample config documents all training options.

## Workflow

1. Download the hand-labelled Sen1Floods11 v1.1 subset with `python scripts/download_sen1floods11.py`; inspect the official surface-water/JRC label meaning in [conversion notes](docs/SEN1FLOODS11.md).
2. Convert aligned SAR and labels into tiled GeoTIFFs; keep no-data separate from background. See [data protocol](docs/DATA.md).
3. Create an event-disjoint manifest using `scripts/make_manifest.py`, then run `floodscope validate data/manifest.csv` and inspect samples.
4. Train U-Net; optionally compare SegFormer using the Transformers extra and a compatible model checkpoint.
5. Evaluate held-out events and inspect per-event metrics. Run VV/VH/VV+VH ablations with `python scripts/run_sar_ablation.py`.
6. Run 1/5/10/25-shot experiments over repeated seeds. The output includes source-only, prototype, and head-only adaptation scores with mean/std summaries; query tiles are never used for adaptation.
7. Launch the optional FastAPI demo with `uvicorn app.main:app --reload`.

## Commands

`floodscope inspect MANIFEST_OR_DIRECTORY` summarizes inputs and displays no data. `floodscope validate MANIFEST` checks alignment, labels, and event leakage. `floodscope train CONFIG` trains the configured model and saves weights plus metadata. `floodscope evaluate CONFIG` reports pixel metrics. `floodscope fewshot CONFIG` compares source-only, prototype, and head-only adaptation over repeated support samples. `floodscope predict --checkpoint ... --image ... --output ... [--confidence-output ...] [--uncertainty-output ...]` writes georeferenced rasters. SegFormer requires the optional `.[transformers]` extra; inputs are adapted from three-channel checkpoint weights to VV/VH.

See [research protocol](docs/RESEARCH.md) for splits, metrics, seeds, and limitations. FloodScope is a research mapping tool, not a warning or evacuation system.

# FloodScope-AI
