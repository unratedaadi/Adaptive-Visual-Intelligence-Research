# Contributing

1. Create an issue describing the change or experiment.
2. Keep data provenance, licenses, sensor/band order, CRS and event splits documented.
3. Do not commit imagery, checkpoints, secrets, or derived large rasters.
4. Run `python -m compileall -q src app` and the available checks before opening a pull request.
5. Report event-wise results and seeds; do not claim model performance without a reproducible evaluation.

For scientific changes, include the hypothesis, data sources, split protocol, metrics, and limitations.
