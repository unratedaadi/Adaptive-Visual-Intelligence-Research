# DefectVision Research

A reproducible research starter for comparing PatchCore and EfficientAD on **authorized images of real manufactured products**. It includes a local inspection dashboard, dataset validation, training/inference commands, benchmark metrics, and a factory collection protocol. It does not bundle generated or third-party images.

## Research question

How do memory-based PatchCore and lightweight teacher–student EfficientAD compare in localization quality, product-level detection, latency, throughput, and memory under controlled changes in resolution and production conditions?

## Current status

This repository is a runnable scaffold, not a claim of trained models or measured results. Collect permitted factory images first, then run the commands below. Model wrappers use Anomalib; verify the installed Anomalib/PyTorch backend and checkpoint behavior on your hardware before a full run. Apple Silicon can be used for pilot MPS experiments, but it is not an edge-device benchmark.

### Real-data pilot status

The official KolektorSDD dataset and group-separated fold 0 are prepared under `data/raw/ksdd_fold0`. No checkpoint or measured score has been produced yet. This Mac currently has less than 3 GB free and Anomalib/Torch initialization is not completing in this session. For training, free at least 10 GB of disk space (more is preferable), use the project Python 3.11 environment, and run the commands below from this project folder. Do not report a score until the benchmark JSON exists.

```bash
cd PatchCore-and-EfficientAD-reproduced-with-benchmark-results
source .venv311/bin/activate
export PYTHONPATH=src
python -u -m defectvision.cli validate-data --data-root data/raw
python -u -m defectvision.cli train --model patchcore --category ksdd_fold0 --data-root data/raw --output models/runs --image-size 256
```

Training downloads the pretrained ImageNet backbone if it is not cached and needs working internet. When training completes, find the printed run directory and checkpoint:

```bash
find models/runs -name model.ckpt -print
python -u -m defectvision.cli benchmark --model patchcore --category ksdd_fold0 --data-root data/raw --checkpoint "<paste-checkpoint-path>" --output reports --image-size 256
```

The resulting JSON in `reports/` contains the held-out image AUROC, pixel AUROC, AUPRO, and thresholded error rates. Send the terminal output or JSON if this Mac still cannot initialize the environment; the same commands can run on a compatible Linux/CUDA machine after copying the project and the prepared dataset.

## Setup

```bash
cd PatchCore-and-EfficientAD-reproduced-with-benchmark-results
/opt/homebrew/bin/python3.11 -m venv .venv311
source .venv311/bin/activate
python -m pip install --editable .
```

Use Python 3.11 for this project. Anomalib 1.2 does not support the Anaconda Python 3.13 environment on this Mac. Run the setup above from the project folder.

If you need the editable-install syntax separately (keep the final `.`; it is the local project argument):

```bash
cd PatchCore-and-EfficientAD-reproduced-with-benchmark-results
/opt/anaconda3/bin/python -m pip install --editable .
```

The `-e option requires 1 argument` error means pip received `-e` without the project path. Avoid typing `-e` by itself or escaping it as `\-e`; use `--editable .` exactly as above.

Check the active environment with `python -c 'import torch; print(torch.__version__, torch.backends.mps.is_available())'` on Apple Silicon.

## Start the application

This repository is a Python project, so `npm run dev` does not apply. From this project directory, start the dashboard with:

```bash
python -m streamlit run defectvision/app.py
```

If your terminal is currently at your home directory, first change into this folder (quote the path because it contains spaces):

```bash
cd PatchCore-and-EfficientAD-reproduced-with-benchmark-results
python -m streamlit run defectvision/app.py
```

Or run the included launcher from the project directory: `sh ./run_dashboard.sh`.

## Data format

Use one directory per product category, with the MVTec-style layout:

```text
data/raw/<category>/
  train/good/*.png                 # normal training only
  test/good/*.png                  # held-out normal
  test/<defect_type>/*.png         # naturally occurring defective products
  ground_truth/<defect_type>/*.png # binary masks; same basename as image
  metadata.csv                     # required for traceable, leakage-aware splits
```

Metadata columns are listed in `docs/DATA_DICTIONARY.md`. For privacy, use a pseudonymous factory ID; keep re-identification keys separately under the factory agreement. Preserve naturally occurring class prevalence and do not make defects to satisfy a quota. `defectvision validate-data --data-root data/raw` checks layout, masks, metadata, and duplicate file hashes without modifying images.

## Train and evaluate

```bash
defectvision validate-data --data-root data/raw
defectvision train --model patchcore --category machined_part --data-root data/raw --output models/runs
defectvision train --model efficientad --category machined_part --data-root data/raw --output models/runs
defectvision benchmark --model patchcore --category machined_part --data-root data/raw --checkpoint models/runs/<run>/weights/model.ckpt --output reports
streamlit run defectvision/app.py
```

The benchmark records image AUROC, pixel AUROC, AUPRO, false rejection and missed-defect rates at an explicitly saved threshold, inference latency/throughput, peak process RSS, and checkpoint size. Results are written as JSON/CSV with run configuration. Do not compare scores from different test sets, thresholds, hardware, or preprocessing as if they were controlled.

## Suggested experiment sequence

1. Pilot on one product family and inspect masks, metadata, and batch/time split integrity.
2. Run both baselines with the same image size, test set, hardware, and warm-up/timing protocol.
3. Repeat at multiple input resolutions; report latency and localization changes.
4. Measure resource use and operating-point error rates; choose threshold on validation only.
5. Hold out production batches, lighting/camera settings, and then whole product categories for domain and cross-category checks.
6. Add sectors/partners only when permissions and label quality support the comparison.

Dataset collection and mask review details are in `docs/FACTORY_DATA_PLAN.md`; experiment controls are in `docs/EXPERIMENT_PROTOCOL.md`. No benchmark results are pre-populated.
