# Research protocol

## Primary question

Does adaptation from a small labelled support set improve flood segmentation on an unseen flood event compared with source-only prediction?

## Splits and few-shot definition

Hold out entire flood events for test. Select support **tiles** from each target event, with 1/5/10/25 shots meaning that many labelled tiles; query tiles are disjoint from support and are never used for gradient updates or prototype construction. Support selection is random and class presence is recorded; do not cherry-pick support tiles to guarantee both classes. Sample support sets with at least five recorded seeds where feasible. Report each event and aggregate mean and standard deviation. Keep all preprocessing statistics local to a tile or fit them on source training only.

## Required comparisons

Source-trained U-Net; head-only fine-tuning on support tiles; class-prototype transfer; optional SegFormer and pretrained encoders only when sensor compatibility and compute are documented. Include a source-only baseline on the same query tiles. Report label type, event split, support selection, seed, checkpoint, preprocessing, and fine-tuning steps. Each shot is one labelled tile, not one pixel or one event.

## Metrics

Aggregate confusion counts across valid pixels before calculating flood IoU, Dice, precision, and recall. The evaluator reports event-level metrics, Brier score, expected calibration error, and false positive rate on pixels optionally labelled as permanent water (class 2). Add boundary F1, area error where valid projected CRS and reliable labels are available, and inference latency for a full report. Never treat invalid pixels or permanent water as flood by default.

## Sensor ablation

Run `python scripts/run_sar_ablation.py --config configs/unet.yaml` to train separate VV, VH, and VV+VH U-Nets and evaluate each on held-out test events. This is a training job; it writes exact run configs and a summary JSON under its output directory.

## Limitations

Flood extent labels can be incomplete, SAR signatures vary with terrain and land cover, and permanent water requires explicit handling. Area is only meaningful with a suitable projected CRS and a stated pixel resolution. These outputs are not a certified warning product and do not infer flood depth.
