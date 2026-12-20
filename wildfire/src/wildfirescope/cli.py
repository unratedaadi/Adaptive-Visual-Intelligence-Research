"""Command line utilities."""

from pathlib import Path
import rasterio
import typer
import numpy as np
import typer
from .indices import nbr, dnbr
from .data import make_chips, write_manifest

app = typer.Typer(help="WildfireScope satellite processing")


@app.command()
def indices(pre: Path, post: Path, output: Path, nir_band: int = 4, swir_band: int = 6):
    """Compute pre/post NBR and dNBR from aligned multiband GeoTIFFs (1-based bands)."""
    with rasterio.open(pre) as src:
        before = src.read(); profile = src.profile.copy()
        transform, crs = src.transform, src.crs
    with rasterio.open(post) as src:
        if src.shape != before.shape[1:] or src.transform != transform or src.crs != crs:
            raise typer.BadParameter("Pre/post rasters must share shape, transform and CRS")
        after = src.read()
    pre_nbr = nbr(before[nir_band - 1], before[swir_band - 1])
    post_nbr = nbr(after[nir_band - 1], after[swir_band - 1])
    profile.update(count=3, dtype="float32", nodata=-9999)
    output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output, "w", **profile) as dst:
        for i, layer in enumerate((pre_nbr, post_nbr, dnbr(pre_nbr, post_nbr)), start=1):
            dst.write(np.where(np.isfinite(layer), layer, -9999).astype("float32"), i)
    typer.echo(f"Wrote pre-NBR, post-NBR, dNBR: {output}")


@app.command()
def tile(pre: Path, post: Path, mask: Path, event_id: str, output_dir: Path,
         manifest: Path, chip_size: int = 256, stride: int = 256):
    """Create aligned image/mask chips for one documented fire event."""
    rows = make_chips(pre, post, mask, output_dir, event_id, chip_size, stride)
    write_manifest(rows, manifest)
    typer.echo(f"Wrote {len(rows)} chips to {manifest}")


@app.command()
def train_cmd(manifest: Path, checkpoint: Path, epochs: int = 20, batch_size: int = 4,
              learning_rate: float = 0.0003, seed: int = 17, include_pre: bool = True,
              include_post: bool = True, burned_value: int = 1, unburned_value: int = 0,
              ignore_value: int = 255):
    """Train baseline U-Net on the chips listed by a CSV manifest."""
    from .training import train
    train(manifest, checkpoint, epochs, batch_size, learning_rate, seed=seed,
          include_pre=include_pre, include_post=include_post, burned_value=burned_value,
          unburned_value=unburned_value, ignore_values=(ignore_value,))


@app.command()
def predict_cmd(checkpoint: Path, pre: Path, post: Path, output: Path,
                threshold: float = 0.5):
    """Write burn probability and binary mask bands to a GeoTIFF."""
    from .training import predict
    predict(checkpoint, pre, post, output, threshold=threshold)
    typer.echo(f"Wrote prediction: {output}")


@app.command()
def evaluate_cmd(manifest: Path, checkpoint: Path, output: Path):
    """Evaluate checkpoint against reference masks and save per-chip metrics."""
    from .training import evaluate
    rows = evaluate(manifest, checkpoint, output)
    typer.echo(f"Evaluated {len(rows)} chips: {output}")


@app.command()
def evaluate_dnbr_cmd(manifest: Path, output: Path, threshold: float = 0.1,
                      nir_band: int = 4, swir_band: int = 6):
    """Evaluate a dNBR threshold against independent reference masks."""
    from .training import evaluate_dnbr
    result=evaluate_dnbr(manifest,output,nir_band,swir_band,threshold)
    typer.echo(f"Evaluated {len(result['per_chip'])} chips: {output}")


if __name__ == "__main__":
    app()
