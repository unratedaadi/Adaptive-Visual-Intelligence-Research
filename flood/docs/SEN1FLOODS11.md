# Preparing Sen1Floods11

Sen1Floods11 v1.1 is hosted in the public `gs://sen1floods11` bucket. The upstream repository reports about 14 GB for the full bucket; this project downloader requests only the hand-labelled S1, label, JRC layers, split folder, and event metadata. Cite Bonafilia et al., CVPR Workshops 2020, and retain the source version and data provenance. See the [official repository](https://github.com/cloudtostreet/Sen1Floods11) and its [bucket layout](https://github.com/cloudtostreet/Sen1Floods11/blob/master/docs/README.md).

## Conversion checklist

1. Install extras with `pip install -e '.[geo,app]'` and install Google Cloud CLI (`gsutil`).
2. Download the hand-labelled subset:

```bash
python scripts/download_sen1floods11.py --output data/raw/sen1floods11
```

3. Generate an event-split template from available chip names, then manually assign complete geographic events. Reserve at least one entire event for validation and one or more for final test. Do not use the official chip-random split as evidence of geographic generalisation.

```bash
python scripts/prepare_sen1floods11.py --write-split-template data/event_splits.csv
```

4. Review the event names and label counts; fill the split column in `data/event_splits.csv`. The converter checks matching chip files, band counts, grids, label/JRC codes, and reports per-chip pixel counts.
5. Convert the labels. Class 1 is hand-labelled surface water outside the JRC permanent-water mask; class 2 is permanent water; class 0 is not-water; class 255 is invalid or ambiguous.

```bash
python scripts/prepare_sen1floods11.py --event-splits data/event_splits.csv
python scripts/make_manifest.py --tiles data/processed --events data/processed/events.csv --output data/manifest.csv
floodscope validate data/manifest.csv
```

6. Configure `manifest` paths in `configs/unet.yaml`, train, evaluate, and run few-shot tests:

```bash
floodscope train configs/unet.yaml
floodscope evaluate configs/evaluate.yaml
floodscope fewshot configs/fewshot.yaml
```

The generated `inspection.csv` and `label_counts.csv` are evidence for data/label audit. Open representative VV/VH/mask chips and visually inspect them before accepting the dataset as verified. Preserve the original source-label masks and record whether pixel metrics are surface-water or flood-only metrics. Sen1Floods11's handwritten mask alone is surface water; flood-only labels are derived using JRC and inherit its limitations.

The event file example is:

```csv
tile,event,split
eventA_0001,eventA,train
eventA_0002,eventA,train
eventB_0001,eventB,validation
eventC_0001,eventC,test
```

The validator refuses event leakage. The reader checks dimensions and the manifest validator checks transform and CRS alignment too.
