# Experiments

Keep event-level split manifests under `data/splits/` (ignored by Git if they contain restricted metadata; publish a sanitized manifest when allowed). Use one config for comparable models and log a separate run directory per seed. The initial code provides spectral indices, a U-Net, prototype utilities and binary metrics; complete the training/data loader before interpreting any model output.
