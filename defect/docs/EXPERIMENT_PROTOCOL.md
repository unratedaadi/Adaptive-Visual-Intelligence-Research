# Benchmark protocol

## Fair comparison

- Freeze dataset manifest, group split, preprocessing, image resolution, and software versions before training.
- Train on normal training images only. Select operating threshold on validation data; never tune on test labels.
- Use identical held-out images and hardware for PatchCore and EfficientAD. Record device, accelerator, precision, batch size, image size, software versions, and power mode if available.
- Set seeds where supported. Repeat runs where stochastic training or selection can affect results.
- For deployment speed, report warm-up count, timed count, batch size (include batch=1), preprocessing inclusion, synchronization method, median and p95 latency. Throughput is measured separately.
- Measure memory after model loading and during inference; distinguish process RSS from device memory when available.
- Report checkpoint bytes and any PatchCore memory-bank size.

## Metrics

Image AUROC evaluates product ranking. Pixel AUROC evaluates per-pixel ranking. AUPRO evaluates overlap quality across regions and must state the integration/FPR range implementation. False rejection rate is the fraction of verified normal products flagged defective. Missed-defect rate is the fraction of verified defective products accepted as normal. Save the threshold and validation rule with every result. Include confidence intervals or repeated-run variation when sample size supports them.

## Experiments

E1 baseline comparison; E2 resolution sweep; E3 memory/model size; E4 latency and throughput; E5 lighting/camera/surface shift; E6 cross-category or cross-site generalization. Report per-product and per-sector results alongside pooled summaries. A pooled AUROC can conceal a failure in one sector.
