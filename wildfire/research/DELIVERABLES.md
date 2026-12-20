# WildfireScope AI research checklist

**Status: 0 of 6 completed**

Items are marked complete only after there is evidence in this repository (data manifest, run configuration, metrics, or report). Source code support alone does not mean a scientific experiment is complete.

- [ ] **Reference masks and nodata handling verified** — document source label meanings, nodata values, remapping, and a visual/sample audit for each dataset release.
- [ ] **U-Net baseline trained** — retain checkpoint provenance, training configuration, event split, and training log.
- [ ] **dNBR baseline compared against deep learning** — evaluate both against the same independent reference masks on held-out events; report chosen threshold and per-event metrics.
- [ ] **Few-shot adaptation completed** — run separate 1/5/10-shot support/query episodes with support seeds and disjoint query chips.
- [ ] **Unseen-fire-event evaluation completed** — record source and target event IDs and ensure no target query or adjacent chip leakage.
- [ ] **Research report with area and severity analysis** — include event-wise quality, projected-area estimates, severity definition/source, uncertainty, and limitations.

## Current evidence

As of this checklist creation, `data/` and `outputs/` contain no imagery, labels, checkpoints, or run results. The repository has implementation support for mask ignore values, U-Net training, dNBR comparison, and per-event segmentation metrics, but no item above has experimental evidence yet. Therefore the completed count remains **0 of 6**.

## Updating status

For each completed item, add a link to the evidence below the checkbox and include the run ID/configuration. Never check off training, comparison, adaptation, or evaluation based only on code being present.
