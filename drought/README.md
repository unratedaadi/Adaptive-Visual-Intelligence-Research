# DroughtScope AI

Research toolkit for detecting vegetation stress from multispectral satellite imagery, with a focus on few-shot adaptation to unseen regions. It is a research prototype, not an operational drought warning system. Stress is not equivalent to drought: disease, harvest, fire and land-use change can produce similar signals.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
droughtscope indices --input data/example/sentinel2_stack.tif --output outputs/indices.tif --bands B2 B3 B4 B8 B11 B12
droughtscope evaluate --reference data/example/reference_mask.tif --prediction data/example/prediction_mask.tif
```

Expected band order for the stack: **B2, B3, B4, B8, B11, B12**. B11/B12 at 20 m should be aligned to the chosen grid with documented resampling; do not imply 10 m SWIR information after upsampling. Inputs should be Sentinel-2 Level-2A surface reflectance, scaled consistently. Cloud and shadow masks should be applied before analysis.

The repository includes runnable preprocessing, index calculation, evaluation, a prototype classifier, a small segmentation baseline and an optional Streamlit viewer. Real model training requires locally staged imagery and reference masks. No real stress labels or model results are fabricated here.

Temporal support includes a seasonally matched pixelwise baseline utility and anomaly CLI. For multi-year time series, supply comparable seasonal observations from other dates/years and require a minimum number of valid observations per pixel. Seasonal baselines should exclude the target observation and any held-out evaluation periods to avoid leakage.

## Project map

- `src/droughtscope/`: CLI, raster IO, indices, metrics, prototype learning, baseline network and data splitting.
- `configs/`: explicit starter configuration.
- `research/`: study protocol, label rules, experiments and limitations.
- `app/`: optional local map viewer.
- `data/`: documented locations for user-provided inputs. Raw data is ignored by git.
- `scripts/`: example workflows.

## Data contract

Each sample is a georeferenced multi-band GeoTIFF and a co-registered integer mask (0 healthy, 1 stress, 2 severe degradation, 255 ignored). Store region, acquisition date, season, sensor, cloud fraction and label provenance in `data/metadata.csv`. Keep complete locations and dates between train/support/test partitions to prevent adjacent-pixel leakage. Proxy labels derived from indices or climate anomalies must be identified as proxy labels and evaluated separately from independent references.

## Reproducibility

Use the same test sites for all methods, report results by region/season/label tier, repeat few-shot support sampling with multiple seeds, and publish mean and spread. Save configuration, commit hash, input manifest and random seed with every run. Never describe confidence as drought probability unless calibrated against suitable independent observations.

See [research/methodology.md](research/methodology.md) and [research/experiments.md](research/experiments.md) before interpreting results.
Track research deliverables in [research/project_status.md](research/project_status.md). The current 0/6 status reflects the absence of staged imagery, validated labels, and recorded training/evaluation outputs.

