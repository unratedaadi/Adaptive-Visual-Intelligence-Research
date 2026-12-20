# Data sources and handling

## Recommended sources

- **MTBS**: US fire perimeters and burn-severity products, principally Landsat-era and standardized at 30 m. Verify the chosen product's label definition and release metadata.
- **ESA FireCCI**: global burned-area products at coarser spatial resolution than Sentinel-2. Use as a separate-resolution evaluation or weak reference, not pixel-exact 10 m truth.
- **Sentinel-2**: optical multispectral imagery. Harmonize reflectance scaling, mask clouds/shadows, and resample 20 m SWIR bands deliberately before combining with 10 m bands.
- **NASA FIRMS**: active-fire thermal detections for event discovery and a distinct map layer. Hotspots are not burned-area masks.

Download from the official providers and review applicable terms, citation requirements, and access conditions. Keep raw data, derived large rasters, and weights out of Git. Put them beneath `data/` and record URLs/product IDs, dates, checksums, licenses, and processing history in a manifest.

## Raster conventions

Use co-registered grids with explicit CRS and transform. Preserve a nodata/validity mask through every operation. Prefer area calculations in a suitable projected CRS; do not assume degrees are metres. dNBR is pre-fire NBR minus post-fire NBR and is a change/severity proxy affected by season, moisture, sensor and acquisition timing.
