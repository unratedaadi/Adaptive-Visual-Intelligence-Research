from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from PIL import Image

from defectvision.engine import _load_image, _predict
from defectvision.models import load_predictor

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "reports" / "inspections.csv"
st.set_page_config(page_title="DefectVision Pro", layout="wide")
st.title("DefectVision Pro")
st.caption("Local research inspection demo · predictions require a trained checkpoint")

with st.sidebar:
    st.header("Model")
    model_name = st.selectbox("Detector", ["patchcore", "efficientad"])
    checkpoint = st.text_input("Checkpoint path", "models/runs/model.ckpt")
    image_size = st.selectbox("Model input size", [256, 384, 512], index=0)
    threshold = st.number_input("Anomaly threshold", value=0.5, min_value=0.0, max_value=1.0)
    st.caption("Set the threshold from validation data for the intended factory operating point.")

tab_inspect, tab_batch, tab_history, tab_bench = st.tabs(["Inspect", "Batch", "History", "Benchmark"])

def inspect_image(image: Image.Image, image_id: str, product_id: str):
    path = Path(checkpoint)
    if not path.is_file():
        st.error(f"Checkpoint not found: {path}")
        return
    try:
        model = load_predictor(model_name, path, image_size)
        tensor = _load_image_from_pil(image, image_size, model_name)
        score, heatmap = _predict(model, tensor)
        predicted = "ANOMALY · REVIEW" if score >= threshold else "NORMAL · PASS"
        c1, c2 = st.columns(2)
        c1.image(image, caption="Inspection image", use_container_width=True)
        hm = (heatmap - heatmap.min()) / (np.ptp(heatmap) + 1e-8)
        c2.image(px.imshow(hm, color_continuous_scale="Inferno").to_image(), caption="Anomaly heatmap", use_container_width=True)
        st.metric("Model anomaly score", f"{score:.4f}")
        st.subheader(predicted)
        record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "image_id": image_id,
                  "product_id": product_id, "model": model_name, "score": score,
                  "threshold": threshold, "decision": predicted}
        HISTORY.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([record]).to_csv(HISTORY, mode="a", header=not HISTORY.exists(), index=False)
    except Exception as exc:
        st.exception(exc)

def _load_image_from_pil(image: Image.Image, size: int, model_name: str):
    from torchvision.transforms import functional as TF
    im = image.convert("RGB").resize((size, size))
    tensor = TF.to_tensor(im)
    if model_name == "patchcore":
        crop = int(size * (224 / 256)); top = (size - crop) // 2
        tensor = tensor[:, top:top + crop, top:top + crop]
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        tensor = (tensor - mean) / std
    return tensor

with tab_inspect:
    upload = st.file_uploader("Upload one product image", type=["png", "jpg", "jpeg", "tif", "bmp"], key="single")
    if upload:
        image = Image.open(upload)
        a, b = st.columns(2)
        image_id = a.text_input("Inspection ID", upload.name)
        product_id = b.text_input("Product ID (optional)", "")
        if st.button("Inspect image", type="primary"):
            inspect_image(image, image_id, product_id)

with tab_batch:
    files = st.file_uploader("Upload a batch", type=["png", "jpg", "jpeg", "tif", "bmp"], accept_multiple_files=True, key="batch")
    if files and st.button("Run batch inspection"):
        rows = []
        ckpt = Path(checkpoint)
        if ckpt.is_file():
            model = load_predictor(model_name, ckpt, image_size)
            for item in files:
                image = Image.open(item)
                score, heat = _predict(model, _load_image_from_pil(image, image_size, model_name))
                rows.append({"image": item.name, "score": score,
                             "decision": "ANOMALY · REVIEW" if score >= threshold else "NORMAL · PASS"})
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
            st.download_button("Download batch CSV", pd.DataFrame(rows).to_csv(index=False), "batch_results.csv")
        else:
            st.error("Enter a valid trained checkpoint path first.")

with tab_history:
    if HISTORY.exists():
        hist = pd.read_csv(HISTORY)
        st.dataframe(hist.sort_values("timestamp_utc", ascending=False), use_container_width=True)
        st.download_button("Export inspection history", hist.to_csv(index=False), "inspection_history.csv")
    else:
        st.info("No local inspection records yet.")

with tab_bench:
    results = list((ROOT / "reports").glob("*.json"))
    if results:
        records = [json.loads(p.read_text()) for p in results]
        frame = pd.DataFrame(records)
        st.dataframe(frame, use_container_width=True)
        if {"model", "image_auroc", "latency_ms_median"}.issubset(frame.columns):
            st.plotly_chart(px.scatter(frame, x="latency_ms_median", y="image_auroc", color="model",
                                       hover_data=[c for c in ["category", "pixel_auroc", "peak_process_rss_mb"] if c in frame]),
                            use_container_width=True)
        st.download_button("Export benchmark table", frame.to_csv(index=False), "benchmark_results.csv")
    else:
        st.info("No benchmark results found. Results appear here after running the CLI benchmark.")
