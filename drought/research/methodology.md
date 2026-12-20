# Methodology

## Research question
Can a multispectral Earth-observation representation with prototype-based few-shot adaptation improve vegetation-stress segmentation in geographically held-out regions, compared with supervised fine-tuning, when target labels are limited to 1, 5, 10, 25 or 50 consistently defined support tiles?

## Scope and interpretation
The target is vegetation condition (healthy, stress, severe degradation), not drought causation. Drought attribution requires independent precipitation and soil-water evidence and remains uncertain. Label provenance is recorded in tiers: independent high-confidence reference, corroborated reference, proxy, and unlabeled.

## Data and preprocessing
Use Sentinel-2 Level-2A surface reflectance as the core sensor. Mask clouds, cirrus and shadows with scene classification/quality data; align B11/B12 to a documented target grid; preserve masks through resampling. Calculate NDVI, NDMI and EVI with consistent reflectance scaling. Build location- and season-matched temporal baselines, with robust statistics over comparable observations. Retain acquisition date, region, crop/land cover, cloud fraction and data provenance.

## Experimental design
Rotate held-out regions (initial candidates: Karnataka, California, Western Cape, subject to data/label feasibility). Keep all tiles from the same geographic site and preferably acquisition period together. Train on source regions; draw support tiles only from target adaptation data; reserve distinct target locations/dates for final test. Compare RGB, multispectral, indices, combined imagery/indices and temporal inputs. Methods: U-Net baseline, stronger available segmentation baseline, frozen pretrained encoder plus head, parameter-efficient adaptation, fine-tuning, prototype segmentation. Use identical splits and input budgets.

## Few-shot definition
One shot is one labelled, fixed-size geospatial tile. Publish the tile size, sampling policy, class coverage and seeds. The held-out test set never contributes to support selection, thresholds, normalization fitting or model selection. Repeat support selection across five or more seeds.

## Metrics
Report class-wise IoU, Dice, precision and recall, boundary F1, calibration error, and affected-area error where suitable independent area references exist. Stratify by region, season and label tier; include mean and variation across support seeds. Do not treat pixel counts as independent samples when calculating uncertainty.

## Labeling
Do not equate low greenness with drought. Prefer field/agency observations or independent validated products; use satellite anomalies and weather/soil moisture only as corroboration or explicitly marked proxies. Exclude ambiguous harvest, fire, construction, cloud/shadow and non-vegetated pixels. Document annotator, evidence and confidence.

