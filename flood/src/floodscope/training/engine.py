from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from floodscope.data.dataset import FloodTileDataset
from floodscope.data.validate import validate_manifest
from floodscope.models import UNet, SegFormer
from floodscope.training.metrics import segmentation_metrics, calibration_metrics


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_config(path: str | Path) -> dict:
    with Path(path).open() as f:
        return yaml.safe_load(f)


def build_model(cfg: dict) -> UNet:
    if cfg.get("model", "unet") == "segformer":
        return SegFormer(cfg.get("classes", 2), cfg.get("pretrained_checkpoint", "nvidia/mit-b0"))
    return UNet(cfg.get("in_channels", 2), cfg.get("classes", 2), cfg.get("width", 32), cfg.get("dropout", 0.0))


def _loader(ds, cfg, shuffle=False):
    return DataLoader(ds, batch_size=cfg.get("batch_size", 8), shuffle=shuffle,
                      num_workers=cfg.get("num_workers", 0), pin_memory=False)


@torch.no_grad()
def evaluate_model(model, loader, device, ignore_index=255):
    model.eval()
    totals = {k: 0.0 for k in ("tp", "fp", "fn")}
    permanent_fp = permanent_n = 0
    calibration = []
    for batch in loader:
        logits = model(batch["image"].to(device))
        pred = logits.argmax(1).cpu()
        if "permanent_water" in batch:
            water = batch["permanent_water"].bool()
            permanent_fp += int(((pred == 1) & water).sum())
            permanent_n += int(water.sum())
        m = segmentation_metrics(pred, batch["mask"], ignore_index)
        for k in totals:
            totals[k] += m[k]
        calibration.append(calibration_metrics(logits.softmax(1).cpu(), batch["mask"], ignore_index))
    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    d = lambda a, b: float(a / b) if b else 0.0
    return {"iou": d(tp, tp + fp + fn), "dice": d(2 * tp, 2 * tp + fp + fn),
            "precision": d(tp, tp + fp), "recall": d(tp, tp + fn),
            "permanent_water_false_positive_rate": d(permanent_fp, permanent_n),
            "brier": float(np.mean([x["brier"] for x in calibration])) if calibration else 0.0,
            "ece": float(np.mean([x["ece"] for x in calibration])) if calibration else 0.0}


def train(config_path: str | Path) -> Path:
    cfg = load_config(config_path)
    issues = validate_manifest(cfg["manifest"])
    if issues:
        raise ValueError("Invalid dataset manifest:\n" + "\n".join(issues))
    random.seed(cfg.get("seed", 7)); np.random.seed(cfg.get("seed", 7)); torch.manual_seed(cfg.get("seed", 7))
    device = choose_device(cfg.get("device", "auto"))
    common = dict(band_indices=cfg.get("band_indices", [1, 2]), normalization=cfg.get("normalization", "identity"))
    train_ds = FloodTileDataset(cfg["manifest"], cfg.get("train_split", "train"), **common)
    val_ds = FloodTileDataset(cfg["manifest"], cfg.get("validation_split", "validation"), **common)
    train_loader = _loader(train_ds, cfg, True); val_loader = _loader(val_ds, cfg)
    model = build_model(cfg).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.get("learning_rate", 3e-4),
                              weight_decay=cfg.get("weight_decay", 1e-4))
    class_weights = cfg.get("class_weights")
    weights = torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=cfg.get("ignore_index", 255))
    out = Path(cfg.get("output_dir", "outputs/unet")); out.mkdir(parents=True, exist_ok=True)
    best = -1.0; history = []
    for epoch in range(cfg.get("epochs", 30)):
        model.train(); running = 0.0
        for batch in tqdm(train_loader, desc=f"epoch {epoch + 1}", leave=False):
            x = batch["image"].to(device); y = batch["mask"].to(device)
            optim.zero_grad(set_to_none=True); logits = model(x); loss = loss_fn(logits, y)
            loss.backward(); optim.step(); running += float(loss.detach())
        metrics = evaluate_model(model, val_loader, device, cfg.get("ignore_index", 255))
        record = {"epoch": epoch + 1, "loss": running / max(1, len(train_loader)), **metrics}
        history.append(record); print(json.dumps(record))
        torch.save({"state_dict": model.cpu().state_dict(), "config": cfg}, out / "last.pt"); model.to(device)
        if metrics["iou"] > best:
            best = metrics["iou"]
            torch.save({"state_dict": model.cpu().state_dict(), "config": cfg}, out / "best.pt"); model.to(device)
    (out / "history.json").write_text(json.dumps(history, indent=2))
    return out / "best.pt"


def evaluate_config(config_path: str | Path) -> dict:
    cfg = load_config(config_path); device = choose_device(cfg.get("device", "auto"))
    ckpt = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=False)
    model = build_model(ckpt["config"]); model.load_state_dict(ckpt["state_dict"]); model.to(device)
    ds = FloodTileDataset(cfg["manifest"], cfg.get("split", "test"),
                          band_indices=cfg.get("band_indices", [1, 2]),
                          normalization=cfg.get("normalization", "identity"))
    metrics = evaluate_model(model, _loader(ds, cfg), device, cfg.get("ignore_index", 255))
    event_indices = {}
    for i, row in enumerate(ds.rows):
        event_indices.setdefault(row["event"], []).append(i)
    metrics["events"] = {
        event: evaluate_model(model, _loader(torch.utils.data.Subset(ds, indices), cfg),
                              device, cfg.get("ignore_index", 255))
        for event, indices in event_indices.items()
    }
    out = Path(cfg.get("output_dir", "outputs/evaluation")); out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2)); return metrics
