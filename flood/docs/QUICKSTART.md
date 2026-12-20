# First run

1. Create `data/images/` and `data/masks/` containing aligned, two-band and one-band GeoTIFF tiles.
2. Create `data/events.csv` with columns `tile,event,split`; assign entire events to `train`, `validation`, or `test` before tiling.
3. Run `python scripts/make_manifest.py --tiles data --events data/events.csv --output data/manifest.csv`.
4. Check with `floodscope inspect data/manifest.csv`.
5. Adjust `normalization` in `configs/unet.yaml` to match source data, then run `floodscope train configs/unet.yaml`.
6. Evaluate held-out events via `floodscope evaluate configs/evaluate.yaml`.
7. Run `floodscope fewshot configs/fewshot.yaml` for prototype transfer. This is a simple baseline; compare with support-only head fine-tuning before drawing conclusions.

For the optional JSON inference API, run `uvicorn app.main:app --reload` from the repository root. `POST /predict` accepts one GeoTIFF. No predictions are persisted by the API.
