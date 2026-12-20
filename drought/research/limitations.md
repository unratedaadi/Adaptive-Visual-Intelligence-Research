# Limitations and safeguards

- Satellite reflectance does not uniquely identify drought; stress may result from disease, harvest, fire or land-use changes.
- Labels may be sparse, delayed, coarse or derived from the same spectral indices used as model inputs, creating circular evaluation.
- Geographic and seasonal shift can invalidate thresholds and calibration.
- Upsampling 20 m SWIR bands to 10 m does not add spatial detail.
- Cloud masking and compositing can bias observations toward clear-sky dates.
- Weather grids are much coarser than Sentinel-2 and should not be presented as pixel-scale measurements.
- Few-shot scores depend strongly on support sampling; report repeated seeds and leakage-safe splits.
- The application is an exploratory mapping aid. It does not forecast drought or issue agricultural warnings.

