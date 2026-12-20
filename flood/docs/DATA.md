# Data and preprocessing protocol

## Expected tile products

Each image is a co-registered, projected, two-band GeoTIFF with VV and VH in the configured order. Each mask has one band: 0 background/non-flood, 1 flood, optional 2 permanent water, and 255 ignored/invalid. Permanent water is excluded from the binary flood loss and separately scored for false positive predictions. Ensure image and mask share CRS, dimensions, transform, and event identity. Never convert nodata into background.

## Sen1Floods11

Obtain the benchmark through its official distribution and follow its terms. Record the exact release, label source (hand-labelled or weak label), event/region metadata, and any conversion steps. Labels and label confidence differ; report results separately. Inspect samples visually before training. Do not claim expert ground truth from weak labels.

## SAR preprocessing choices

Sen1Floods11 v1.1's Sentinel-1 chips are already VV/VH backscatter in dB. Keep `normalization: identity` (the reader still applies per-tile 2nd/98th percentile scaling) and do not apply `log1p` to dB values. `log1p_db` is only for nonnegative linear-power rasters. Record the exact release and units. The supplied data are already preprocessed chips; do not silently reprocess them. For independently acquired scenes, record calibration, orbit, terrain correction, speckle filtering, incidence angle handling, and no-data masking from SNAP or Earth Engine.

Sen1Floods11 hand masks use `-1` for invalid, `0` for not-water, and `1` for surface water. They do not by themselves separate floodwater from permanent water. The `JRCWaterHand` layer is a permanent-water indicator; when deriving flood-only labels, use hand water AND JRC non-permanent water. Retain permanent water as class 2 for separate false-positive analysis and map `-1`/unknown JRC pixels to ignore (255). The supplied `prepare_sen1floods11.py` converter implements this mapping and saves `inspection.csv` plus aggregate label counts for review.

Tiles should not cross geographic split boundaries. Create splits by complete event or region before tiling; spatially adjacent patches must not leak across train, validation, and test. Use independent test events only once for final reporting.
