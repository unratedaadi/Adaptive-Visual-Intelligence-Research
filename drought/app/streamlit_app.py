import sys
from pathlib import Path
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from droughtscope.raster import read_raster
from droughtscope.indices import vegetation_indices

st.set_page_config(page_title="DroughtScope AI", layout="wide")
st.title("DroughtScope AI")
st.caption("Exploratory vegetation-stress mapping from multispectral satellite imagery")
st.warning("A stress signal does not establish drought causation. This research prototype is not a drought forecast or agricultural warning service.")
source = st.file_uploader("Upload a co-registered GeoTIFF stack (B2, B3, B4, B8, B11, B12)", type=["tif", "tiff"])
if source:
    temp = Path("/tmp/droughtscope-upload.tif")
    temp.write_bytes(source.getvalue())
    stack, profile = read_raster(temp)
    if stack.shape[0] < 6:
        st.error("Expected at least six bands in the documented order.")
    else:
        ndvi, ndmi, evi = vegetation_indices(stack[:6])
        a, b, c = st.columns(3)
        for col, name, layer in [(a,"NDVI",ndvi),(b,"NDMI",ndmi),(c,"EVI",evi)]:
            col.subheader(name)
            fig, ax = plt.subplots(figsize=(5,4)); im=ax.imshow(layer, cmap="RdYlGn"); ax.axis("off"); fig.colorbar(im, ax=ax, shrink=.75)
            col.pyplot(fig); plt.close(fig)
        st.info(f"Raster: {profile['width']} × {profile['height']} pixels. Add a trained checkpoint and reference labels to enable model inference and evaluation.")
else:
    st.write("Upload a surface-reflectance stack to inspect vegetation indices. Cloud/shadow masking, band alignment, and seasonal baselines should be prepared before interpreting the layers.")

