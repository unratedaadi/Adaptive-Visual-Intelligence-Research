"""Training and inference routines for the baseline U-Net."""
from pathlib import Path
import json
import torch
from torch import nn
from torch.utils.data import DataLoader
from .models.unet import UNet
from .metrics import binary_metrics
from .baselines import dnbr_prediction


def choose_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def train(manifest: Path, output: Path, epochs=20, batch_size=4, lr=3e-4, bands=None, seed=17,
          include_pre=True, include_post=True, burned_value=1, unburned_value=0, ignore_values=(255,)):
    from .data import RasterChipDataset
    torch.manual_seed(seed)
    ds = RasterChipDataset(manifest, bands=bands, include_pre=include_pre, include_post=include_post,
                           burned_value=burned_value, unburned_value=unburned_value,
                           ignore_values=ignore_values)
    if not len(ds): raise ValueError("Training manifest contains no samples")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)
    x, _, _ = ds[0]
    model = UNet(in_channels=x.shape[0]).to(choose_device())
    optim = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    device = choose_device()
    model.train()
    for epoch in range(epochs):
        losses=[]
        for images, masks, _ in loader:
            images=images.to(device); masks=masks.to(device)
            valid=(masks != 255).unsqueeze(1)
            target=(masks == 1).float().unsqueeze(1)
            optim.zero_grad(); logits=model(images)
            pixel_loss=nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
            loss=(pixel_loss * valid).sum() / valid.sum().clamp_min(1)
            loss.backward(); optim.step(); losses.append(loss.item())
        print(f"epoch {epoch+1}/{epochs} loss={sum(losses)/len(losses):.5f}")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "in_channels": x.shape[0], "seed": seed}, output)
    return output


@torch.no_grad()
def predict(checkpoint: Path, pre: Path, post: Path, output: Path, bands=None, threshold=.5):
    import numpy as np
    import rasterio
    with rasterio.open(pre) as a, rasterio.open(post) as b:
        if (a.shape, a.transform, a.crs) != (b.shape, b.transform, b.crs): raise ValueError("Input rasters must align")
        profile=a.profile.copy(); x=a.read(bands).astype("float32"); y=b.read(bands).astype("float32")
    if np.nanmax(x)>2: x/=10000
    if np.nanmax(y)>2: y/=10000
    arr=np.nan_to_num(np.concatenate([x,y]), nan=0, posinf=0, neginf=0)
    ckpt=torch.load(checkpoint, map_location="cpu", weights_only=False)
    model=UNet(in_channels=ckpt["in_channels"]); model.load_state_dict(ckpt["state_dict"]); model.eval().to(choose_device())
    probs=torch.sigmoid(model(torch.from_numpy(arr[None]).to(choose_device())))[0,0].cpu().numpy()
    profile.update(count=2, dtype="float32", nodata=-9999)
    output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output,"w",**profile) as ds:
        ds.write(probs.astype("float32"),1); ds.write((probs>=threshold).astype("float32"),2)
        ds.set_band_description(1,"burn_probability"); ds.set_band_description(2,"burned_mask")
    return probs


def evaluate(manifest: Path, checkpoint: Path, output_json: Path, bands=None):
    from .data import RasterChipDataset
    ds=RasterChipDataset(manifest,bands=bands); ckpt=torch.load(checkpoint,map_location="cpu",weights_only=False)
    model=UNet(in_channels=ckpt["in_channels"]); model.load_state_dict(ckpt["state_dict"]); model.eval().to(choose_device())
    rows=[]
    with torch.no_grad():
        for i in range(len(ds)):
            x,y,event=ds[i]; p=torch.sigmoid(model(x[None].to(choose_device())))[0,0].cpu().numpy()
            labels=y.numpy(); valid=labels != 255
            rows.append({"event_id":event,**binary_metrics(p,labels==1,valid_mask=valid),"valid_pixels":int(valid.sum())})
    per_event=[]
    for event in sorted({r['event_id'] for r in rows}):
        group=[r for r in rows if r['event_id']==event]
        per_event.append({"event_id":event,"chips":len(group),**{k:float(sum(r[k] for r in group)/len(group)) for k in ("iou","dice","precision","recall")}})
    result={"per_chip":rows,"per_event_macro":per_event,"overall_event_macro":{k:float(sum(r[k] for r in per_event)/len(per_event)) for k in ("iou","dice","precision","recall")} if per_event else {}}
    output_json.parent.mkdir(parents=True,exist_ok=True); output_json.write_text(json.dumps(result,indent=2))
    return result


def evaluate_dnbr(manifest: Path, output_json: Path, nir_band=4, swir_band=6, threshold=.1):
    """Compare dNBR threshold candidates against reference labels (not derived labels)."""
    import numpy as np
    import rasterio
    from .data import RasterChipDataset
    ds=RasterChipDataset(manifest); rows=[]
    for row in ds.rows:
        with rasterio.open(row['pre']) as a, rasterio.open(row['post']) as b:
            pn=a.read(nir_band).astype('float32'); ps=a.read(swir_band).astype('float32')
            qn=b.read(nir_band).astype('float32'); qs=b.read(swir_band).astype('float32')
        for arr in (pn,ps,qn,qs):
            if np.nanmax(arr)>2: arr/=10000
        pre_nbr=(pn-ps)/(pn+ps+1e-8); post_nbr=(qn-qs)/(qn+qs+1e-8)
        pred=dnbr_prediction(pre_nbr,post_nbr,threshold)
        with rasterio.open(row['mask']) as m:
            labels=m.read(1); valid=m.read_masks(1)>0
            if m.nodata is not None: valid &= labels != m.nodata
            valid &= labels != 255
        rows.append({'event_id':row['event_id'],**binary_metrics(pred,labels==1,valid_mask=valid)})
    events=[]
    for event in sorted({r['event_id'] for r in rows}):
        group=[r for r in rows if r['event_id']==event]
        events.append({'event_id':event,**{k:float(np.mean([r[k] for r in group])) for k in ('iou','dice','precision','recall')}})
    result={'threshold':threshold,'per_chip':rows,'per_event_macro':events}
    output_json.parent.mkdir(parents=True,exist_ok=True); output_json.write_text(json.dumps(result,indent=2))
    return result
