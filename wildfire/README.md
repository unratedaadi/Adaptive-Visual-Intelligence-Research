# WildfireScope AI

Research code for few-shot burned-area mapping from pre-fire and post-fire satellite imagery. The current implementation provides a multispectral U-Net baseline, GeoTIFF chip preparation, NBR/dNBR utilities, prediction export, and core binary segmentation metrics.

> This is a research prototype. It does not predict fire spread, issue emergency warnings, or provide expert ecological damage assessment. It includes no trained weights or benchmark results.

## Setup

Requires Python 3.11 or newer. Rasterio and PyTorch can be platform-sensitive; install a suitable PyTorch build for your operating system.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e '.[dev,app]'
wildfirescope --help
```

## Data expectations

Inputs are co-registered multiband GeoTIFFs: pre-fire image, post-fire image, and a reference mask. They must share width, height, affine transform, and CRS. Mask class `1` means burned; `0` means unburned; `255`, raster nodata, and unrecognized values are ignored. Invalid imagery pixels are excluded from loss. Common integer reflectance values are divided by 10,000; adapt preprocessing if your product uses another scale.

Download data directly from its provider, review its license/terms, and record product identifiers and processing details. Data and model weights belong under ignored directories and must not be committed. See [research/data.md](research/data.md).

## Baseline workflow

```bash
# Tile one event into aligned chips and a CSV manifest
wildfirescope tile pre.tif post.tif burned_mask.tif EVENT_ID data/chips data/train.csv \
  --chip-size 256 --stride 256

# Calculate pre-NBR, post-NBR, and dNBR (set band indexes for your stack)
wildfirescope indices pre.tif post.tif data/dnbr.tif --nir-band 4 --swir-band 6

# Train the baseline
wildfirescope train-cmd data/train.csv checkpoints/unet.pt --epochs 20 --batch-size 4

# Predict: output bands are burn probability and thresholded mask
wildfirescope predict-cmd checkpoints/unet.pt pre.tif post.tif outputs/prediction.tif

# Evaluate chips from a separate manifest
wildfirescope evaluate-cmd data/test.csv checkpoints/unet.pt outputs/metrics.json

# Compare a dNBR threshold with the same independent reference masks
wildfirescope evaluate-dnbr-cmd data/test.csv outputs/dnbr.json --threshold 0.1

# Launch the raster viewer
streamlit run app/streamlit_app.py
```

Training uses every row in its manifest. Keep entire test fire events out of training and target support tiles disjoint from query tiles. Metrics ignore invalid pixels and include per-event macro summaries. For post-fire-only input use `--include-pre false`; compare with paired imagery using identical event splits and training settings. Review [research/methodology.md](research/methodology.md) before interpreting results.

## Repository map

- `src/wildfirescope/`: preprocessing helpers, dataset, U-Net, prototype utilities, training/inference, and metrics.
- `configs/`: experiment configuration.
- `research/`: protocol, dataset notes, and limitations.
- `app/`: Streamlit prediction raster viewer.
- `experiments/`, `evaluation/`, `preprocessing/`: workflow notes.

## Current scope

Implemented code is an executable starting baseline, not the entire research plan. Pretrained EO checkpoint support, full episodic few-shot training, comprehensive uncertainty/calibration and boundary metrics, FIRMS integration, and a production application are not implemented. No performance scores are published until run on documented reference data.

Track the six research deliverables in [research/DELIVERABLES.md](research/DELIVERABLES.md). They remain open until evidence is recorded.

## License

Software is released under the MIT License. Dataset and pretrained-weight terms remain those of their respective providers; see [LICENSE](LICENSE) and [research/data.md](research/data.md).
