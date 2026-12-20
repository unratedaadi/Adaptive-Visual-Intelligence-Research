from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from floodscope.data.dataset import FloodTileDataset
from floodscope.training.engine import build_model, choose_device, load_config, evaluate_model
from floodscope.training.metrics import segmentation_metrics


@torch.no_grad()
def prototype_predict(model, support_x: torch.Tensor, support_y: torch.Tensor,
                      query_x: torch.Tensor, ignore_index: int = 255) -> torch.Tensor:
    """Nearest class-prototype prediction in the U-Net decoder feature map."""
    model.eval()
    if hasattr(model, "forward_features"):
        feats, _ = model.forward_features(support_x)
        q_feats, _ = model.forward_features(query_x)
    else:
        # Fallback for compatible models without a feature API.
        feats = model(support_x)
        q_feats = model(query_x)
    protos = []
    for cls in (0, 1):
        mask = (support_y == cls) & (support_y != ignore_index)
        if not mask.any():
            raise ValueError(f"Support set contains no valid pixels for class {cls}")
        proto = feats.permute(0, 2, 3, 1)[mask].mean(0)
        protos.append(torch.nn.functional.normalize(proto, dim=0))
    q = torch.nn.functional.normalize(q_feats, dim=1)
    scores = torch.stack([(q * p[None, :, None, None]).sum(1) for p in protos], dim=1)
    return scores.argmax(1)


def run_fewshot(config_path: str | Path) -> list[dict]:
    """Repeated event-wise prototype evaluation on disjoint support/query tiles."""
    cfg = load_config(config_path)
    device = choose_device(cfg.get("device", "auto"))
    ckpt = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=False)
    model = build_model(ckpt["config"]); model.load_state_dict(ckpt["state_dict"]); model.to(device)
    ds = FloodTileDataset(cfg["manifest"], None, band_indices=cfg.get("band_indices", [1, 2]),
                          normalization=cfg.get("normalization", "identity"))
    with Path(cfg["manifest"]).open(newline="") as f: rows = list(csv.DictReader(f))
    indices = [i for i, row in enumerate(rows) if row["split"] == cfg.get("target_split", "test")]
    events = sorted({rows[i]["event"] for i in indices})
    shots = cfg.get("shots", [1, 5, 10, 25]); seeds = cfg.get("seeds", [11, 22, 33, 44, 55])
    records = []
    for event in events:
        event_idx = [i for i in indices if rows[i]["event"] == event]
        for seed in seeds:
            for k in shots:
                shuffled = event_idx.copy()
                random.Random(seed).shuffle(shuffled)
                if len(shuffled) <= k:
                    continue
                # Select support tiles with both classes when the event has them.
                # This only reads support masks, never query masks for adaptation.
                support_idx = shuffled[:k]
                # Support selection depends only on the support masks. Record
                # class presence instead of selecting tiles based on labels,
                # which otherwise biases the shot protocol.
                has = set()
                for idx in support_idx:
                    has |= set(torch.unique(ds[idx]["mask"]).tolist()) & {0, 1}
                query_idx = [i for i in shuffled if i not in support_idx]
                if has != {0, 1}:
                    records.append({"event": event, "seed": seed, "shots": k,
                                    "skipped": "support set lacks flood or background pixels"})
                    continue
                support = next(iter(DataLoader(Subset(ds, support_idx), batch_size=k)))
                x = support["image"].to(device); y = support["mask"].to(device)
                model.eval(); all_pred = []; all_target = []; source_pred = []; tuned_pred = []
                with torch.no_grad():
                    for batch in DataLoader(Subset(ds, query_idx), batch_size=cfg.get("batch_size", 8)):
                        qx = batch["image"].to(device)
                        pred = prototype_predict(model, x, y, qx, cfg.get("ignore_index", 255)).cpu()
                        source_pred.append(model(qx).argmax(1).cpu())
                        if cfg.get("include_head_finetune", True):
                            tuned_pred.append(head_finetune_predict(model, x, y, qx,
                                steps=cfg.get("finetune_steps", 20), lr=cfg.get("finetune_lr", 1e-3),
                                ignore_index=cfg.get("ignore_index", 255)).cpu())
                        all_pred.append(pred); all_target.append(batch["mask"])
                pred = torch.cat(all_pred); target = torch.cat(all_target)
                srcm = segmentation_metrics(torch.cat(source_pred), target, cfg.get("ignore_index", 255))
                protom = segmentation_metrics(pred, target, cfg.get("ignore_index", 255))
                result = {"event": event, "seed": seed, "shots": k, "query_tiles": len(query_idx),
                    "source_only": {k: v for k, v in srcm.items() if k in {"iou", "dice", "precision", "recall"}},
                    "prototype": {k: v for k, v in protom.items() if k in {"iou", "dice", "precision", "recall"}}}
                if tuned_pred:
                    tuned = segmentation_metrics(torch.cat(tuned_pred), target, cfg.get("ignore_index", 255))
                    result["head_finetune"] = {k: v for k, v in tuned.items() if k in {"iou", "dice", "precision", "recall"}}
                records.append(result)
    out = Path(cfg.get("output_dir", "outputs/fewshot")); out.mkdir(parents=True, exist_ok=True)
    (out / "fewshot_results.json").write_text(json.dumps(records, indent=2))
    summary = {}
    for shots_n in shots:
        for method in ("source_only", "prototype", "head_finetune"):
            vals = [r[method]["iou"] for r in records if r.get("shots") == shots_n and method in r]
            if vals:
                summary.setdefault(str(shots_n), {})[method] = {
                    "iou_mean": float(np.mean(vals)),
                    "iou_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "runs": len(vals)}
    (out / "fewshot_summary.json").write_text(json.dumps(summary, indent=2))
    return records


def head_finetune_predict(model, support_x: torch.Tensor, support_y: torch.Tensor,
                          query_x: torch.Tensor, steps: int = 20, lr: float = 1e-3,
                          ignore_index: int = 255) -> torch.Tensor:
    """Adapt only U-Net's final 1x1 segmentation head on target support labels."""
    import copy
    adapted = copy.deepcopy(model)
    for p in adapted.parameters(): p.requires_grad_(False)
    for p in adapted.head.parameters(): p.requires_grad_(True)
    optimizer = torch.optim.Adam(adapted.head.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=ignore_index)
    adapted.eval()  # keep frozen encoder batchnorm/dropout state fixed
    with torch.enable_grad():
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(adapted(support_x), support_y)
            loss.backward(); optimizer.step()
    adapted.eval()
    with torch.no_grad(): return adapted(query_x).argmax(1)
