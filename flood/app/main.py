"""Small optional API for uploading a georeferenced multi-band tile."""
from pathlib import Path
import base64
import io
import tempfile

import numpy as np
import rasterio
import torch
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile

from floodscope.training.engine import build_model, choose_device
from floodscope.geo.area import flooded_area_km2
from floodscope.data.dataset import normalize_image

app = FastAPI(title="FloodScope AI", version="0.1.0")
CHECKPOINT = Path("outputs/unet/best.pt")


@app.get("/health")
def health():
    return {"status": "ok", "checkpoint_available": CHECKPOINT.exists()}


@app.get("/")
def index():
    from fastapi.responses import HTMLResponse
    return HTMLResponse("""<!doctype html><meta charset='utf-8'><title>FloodScope AI</title>
<h1>FloodScope AI</h1><p>Research flood extent demo. Upload a two-band VV/VH GeoTIFF tile.</p>
<input id='file' type='file' accept='.tif,.tiff'><button onclick='run()'>Map flood extent</button>
<pre id='result'></pre><img id='preview' style='max-width:90vw;image-rendering:pixelated'>
<script>async function run(){const f=document.querySelector('#file').files[0];if(!f)return;
const d=new FormData();d.append('file',f);const r=await fetch('/predict',{method:'POST',body:d});
const j=await r.json();document.querySelector('#result').textContent=JSON.stringify(j,null,2);
if(j.preview_png)document.querySelector('#preview').src='data:image/png;base64,'+j.preview_png;
}</script>""")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not CHECKPOINT.exists():
        raise HTTPException(503, "Train a model first; checkpoint not found")
    suffix = Path(file.filename or "tile.tif").suffix or ".tif"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(await file.read()); tmp.flush()
        ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False); cfg = ckpt["config"]
        model = build_model(cfg); model.load_state_dict(ckpt["state_dict"]); device = choose_device(cfg.get("device", "auto")); model.to(device).eval()
        with rasterio.open(tmp.name) as ds:
            raw = ds.read(cfg.get("band_indices", [1, 2])).astype("float32")
            x = torch.from_numpy(normalize_image(raw, ds.dataset_mask() > 0, cfg.get("normalization", "identity"))).unsqueeze(0)
            with torch.no_grad():
                probs = model(x.to(device)).softmax(1)[0, 1].cpu().numpy()
            mask = (probs >= .5).astype("uint8")
            try: area = flooded_area_km2(mask, ds.transform, ds.crs)
            except ValueError: area = None
            rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
            rgba[mask == 1] = [0, 150, 255, 170]
            preview = io.BytesIO(); Image.fromarray(rgba, mode="RGBA").save(preview, format="PNG")
            return {"width": ds.width, "height": ds.height, "flood_fraction": float(mask.mean()),
                    "estimated_area_km2": area, "mean_flood_confidence": float(probs[mask == 1].mean()) if mask.any() else 0.0,
                    "preview_png": base64.b64encode(preview.getvalue()).decode("ascii"),
                    "note": "Research estimate; validate against event-specific ground truth."}
