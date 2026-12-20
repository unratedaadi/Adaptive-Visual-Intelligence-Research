# Preprocessing

The `wildfirescope indices` command writes a three-band GeoTIFF containing pre-NBR, post-NBR and dNBR. Its default band positions assume NIR and SWIR are 1-based bands 4 and 6; pass explicit indices for your input stack. Inputs must already be aligned and cloud masked. See `research/data.md` before building chips.
