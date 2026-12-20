# Research protocol

## Question
Can a pretrained Earth-observation representation with prototype adaptation improve burned-area segmentation on a held-out fire event with 1, 5, or 10 labelled support tiles?

## Unit of separation
Split by complete fire event (and preferably region), never by random adjacent tiles. The target event's support tiles are sampled only from its adaptation partition; query tiles remain disjoint. Publish event IDs and support sampling seeds.

## Inputs and targets
Use aligned pre-fire and post-fire multispectral imagery with valid-data masks. Record sensor, acquisition dates, band order, scale factors, cloud mask, CRS, pixel size and resampling. Reference burned-area masks must retain their source and class semantics. Treat dNBR thresholds as a baseline or candidate label source, not authoritative truth.

## Experiments
1. dNBR threshold baseline versus U-Net supervised baseline.
2. Post-fire-only versus paired pre/post imagery using identical event splits, seeds, and optimization budget.
3. Pretrained encoder versus randomly initialized encoder.
4. Fine-tuning versus burned/unburned prototype prediction.
5. 1/5/10-shot target adaptation, repeated over at least five support seeds.
6. Held-out event and, where compatible labels exist, cross-sensor evaluation.
7. Ablations for pre/post inputs, NBR/dNBR features and uncertainty handling.

## Metrics and reporting
Report event-wise and macro-averaged IoU, Dice, precision, recall, boundary F1, burned-area error in hectares, and calibration where confidence is emitted. Include mean and standard deviation across support seeds and disclose invalid pixels. Do not treat tile-level sample count as independent event count. dNBR-derived labels used for training are not independent ground truth; evaluate against separately reviewed reference data wherever possible.

## Label policy

Map source value `1` to burned and `0` to unburned. Map source nodata, `255`, and any unrecognized class to ignore. Ignore pixels are excluded from loss and metrics. Preserve source masks and document all remapping.

## Reproducibility
Store configuration, software versions, event split manifest, random seeds, checkpoint provenance and command line with each run. Never report placeholder scores as measurements.
