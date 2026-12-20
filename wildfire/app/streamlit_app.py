"""Minimal viewer for inspecting an exported prediction raster."""

from pathlib import Path
import streamlit as st
import rasterio
import matplotlib.pyplot as plt

st.set_page_config(page_title="WildfireScope AI", layout="wide")
st.title("WildfireScope AI")
st.caption("Research viewer · predictions are not emergency alerts")
path = st.text_input("Prediction GeoTIFF path", "outputs/prediction.tif")
if Path(path).is_file():
    with rasterio.open(path) as src:
        band = src.read(1, masked=True)
        st.write({"CRS": str(src.crs), "shape": src.shape, "transform": str(src.transform)})
    fig, ax = plt.subplots()
    im = ax.imshow(band, cmap="inferno")
    ax.set_axis_off()
    fig.colorbar(im, ax=ax, label="Burn probability / mapped value")
    st.pyplot(fig)
else:
    st.info("Export a prediction GeoTIFF to outputs/ or enter its path above.")
