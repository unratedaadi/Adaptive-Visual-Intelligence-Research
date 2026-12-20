from __future__ import annotations

import json
import os
import platform
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from .data import category_root
from .metrics import aupro, image_auroc, operating_rates, pixel_auroc
from .models import build_model, load_predictor


def train(model_name: str, category: str, data_root: Path, output: Path, image_size: int = 256,
          seed: int = 42) -> Path:
    from .models import ensure_legacy_numpy_compat
    ensure_legacy_numpy_compat()
    from anomalib.data import Folder, TaskType
    from anomalib.data.image.folder import FolderDataset
    from anomalib.engine import Engine

    torch.manual_seed(seed); np.random.seed(seed)
    root = category_root(data_root, category)
    datamodule = Folder(
        name=category, root=str(root), normal_dir="train/good", abnormal_dir="test/defect",
        normal_test_dir="test/good", mask_dir="ground_truth/defect", train_batch_size=1,
        eval_batch_size=1, num_workers=0, image_size=(image_size, image_size),
        val_split_mode="none", test_split_mode="from_dir", seed=seed,
    )
    model = build_model(model_name, image_size)
    if model_name.lower() == "efficientad":
        # EfficientAD uses an auxiliary image folder for its student penalty.
        # Use the permitted normal training images for a self-contained industrial pilot.
        model.imagenet_dir = root / "train"
    run_dir = output / f"{model_name}_{category}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    datamodule.setup(stage="fit")
    datamodule.val_data = FolderDataset(
        name=category, task=TaskType.SEGMENTATION, root=str(root), normal_dir="validation/good",
        split="full", transform=datamodule.eval_transform,
    )
    max_epochs = 1 if model_name.lower() == "patchcore" else 100
    engine = Engine(default_root_dir=str(run_dir), accelerator="auto", max_epochs=max_epochs)
    engine.fit(model=model, datamodule=datamodule)
    config = {"model": model_name, "category": category, "image_size": image_size,
              "seed": seed, "anomalib_version": __import__("anomalib").__version__}
    (run_dir / "run_config.json").write_text(json.dumps(config, indent=2))
    return run_dir


def _load_image(path: Path, size: int, model_name: str = "patchcore") -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize((size, size))
    tensor = TF.to_tensor(image)
    if model_name.lower() == "patchcore":
        crop = int(size * (224 / 256)); top = (size - crop) // 2
        tensor = tensor[:, top:top + crop, top:top + crop]
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        tensor = (tensor - mean) / std
    return tensor


def _predict(model, tensor: torch.Tensor) -> tuple[float, np.ndarray]:
    with torch.inference_mode():
        result = model.model(tensor[None])
    if isinstance(result, dict):
        heatmap = result["anomaly_map"]
        score = result.get("pred_score", heatmap.flatten(1).amax(dim=1))
    else:
        heatmap = result
        score = heatmap.flatten(1).amax(dim=1)
    if isinstance(score, torch.Tensor): score = float(score.flatten()[0].cpu())
    if isinstance(heatmap, torch.Tensor): heatmap = heatmap.squeeze().cpu().numpy()
    return float(score), np.asarray(heatmap, dtype=np.float32)


def benchmark(model_name: str, category: str, data_root: Path, checkpoint: Path, output: Path,
              image_size: int = 256, threshold: float | None = None) -> Path:
    root = category_root(data_root, category)
    model = load_predictor(model_name, checkpoint, image_size)
    samples: list[tuple[Path, int, Path | None]] = []
    for image in sorted((root / "test/good").glob("*")):
        if image.is_file(): samples.append((image, 0, None))
    gt_root = root / "ground_truth"
    for defect_dir in sorted(p for p in (root / "test").iterdir() if p.is_dir() and p.name != "good"):
        for image in sorted(p for p in defect_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}):
            mask = gt_root / defect_dir.name / f"{image.stem}.png"
            samples.append((image, 1, mask if mask.exists() else None))
    if not samples: raise ValueError("No test images found")

    threshold_rule = "provided"
    if threshold is None:
        # Select the operating point using normal validation images only.
        import pandas as pd
        metadata_path = root / "metadata.csv"
        if not metadata_path.is_file():
            raise ValueError("metadata.csv is required to select a validation threshold")
        metadata = pd.read_csv(metadata_path, dtype=str).fillna("")
        validation = metadata[(metadata["split"] == "validation") & (metadata["label"] == "normal")]
        if validation.empty:
            raise ValueError("No normal validation images available for threshold selection")
        val_scores = []
        for relative in validation["relative_path"]:
            score, _ = _predict(model, _load_image(root / relative, image_size, model_name))
            val_scores.append(score)
        threshold = float(np.quantile(val_scores, 0.99))
        threshold_rule = "normal_validation_99th_percentile"

    # Warm-up and synchronized batch-one timing.
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    for _ in range(5):
        _predict(model, _load_image(samples[0][0], image_size, model_name).to(device))
    scores, labels, maps, masks, latencies = [], [], [], [], []
    mask_coverage = 0
    for image, label, mask_path in samples:
        tensor = _load_image(image, image_size, model_name).to(device)
        if device.type == "cuda": torch.cuda.synchronize()
        start = time.perf_counter()
        score, heatmap = _predict(model, tensor)
        if device.type == "cuda": torch.cuda.synchronize()
        latencies.append((time.perf_counter() - start) * 1000)
        scores.append(score); labels.append(label); maps.append(heatmap)
        if mask_path is not None:
            mask_image = Image.open(mask_path).convert("L").resize((image_size, image_size))
            if model_name.lower() == "patchcore":
                crop = int(image_size * (224 / 256)); top = (image_size - crop) // 2
                mask_image = mask_image.crop((top, top, top + crop, top + crop))
            mask = np.array(mask_image) > 0
            masks.append(mask); mask_coverage += 1
        elif label == 0:
            masks.append(np.zeros((image_size, image_size), dtype=bool))
        else:
            # Preserve alignment while excluding unannotated anomalies from pixel metrics.
            masks.append(None)
    labels_np, scores_np = np.asarray(labels), np.asarray(scores)
    valid = [i for i, mask in enumerate(masks) if mask is not None]
    mask_array = np.stack([masks[i] for i in valid]) if valid else np.empty((0, image_size, image_size))
    map_array = np.stack([maps[i] for i in valid]) if valid else np.empty((0, image_size, image_size))
    stats = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = stats / (1024 if platform.system() == "Darwin" else 1024 * 1024)
    result = {
        "model": model_name, "category": category, "checkpoint": str(checkpoint),
        "image_size": image_size, "threshold": threshold,
        "threshold_rule": threshold_rule,
        "n_test": len(samples), "n_normal": int((labels_np == 0).sum()),
        "n_defective": int((labels_np == 1).sum()), "annotated_defect_count": mask_coverage,
        "image_auroc": image_auroc(labels_np, scores_np),
        "pixel_auroc": pixel_auroc(mask_array, map_array) if len(valid) else None,
        "aupro_max_fpr_0_3": aupro(mask_array, map_array) if len(valid) else None,
        **operating_rates(labels_np, scores_np, threshold),
        "latency_ms_median": float(np.median(latencies)),
        "latency_ms_p95": float(np.quantile(latencies, .95)),
        "throughput_per_second_batch1": float(1000 / np.mean(latencies)),
        "peak_process_rss_mb": peak_rss_mb,
        "checkpoint_size_mb": checkpoint.stat().st_size / (1024 * 1024),
        "device": str(device), "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{model_name}_{category}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(result, indent=2))
    return path
