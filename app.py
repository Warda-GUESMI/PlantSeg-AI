"""Streamlit interface for PlantSeg-AI."""

import io
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from inference import load_model, make_overlay, predict_probabilities  # noqa: E402

DEFAULT_CHECKPOINT = "checkpoints/best_model.pth"

st.set_page_config(page_title="PlantSeg-AI", page_icon="🌿", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def get_model(checkpoint_path, modified_time):
    # modified_time only serves to refresh the cache when the file changes
    return load_model(checkpoint_path)


def to_png_bytes(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


# ---------- Sidebar ----------
st.sidebar.title("🌿 PlantSeg-AI")
st.sidebar.caption("Segmentation of diseased regions on plant leaves")

checkpoint_path = st.sidebar.text_input("Model checkpoint", DEFAULT_CHECKPOINT)
threshold = st.sidebar.slider("Detection threshold", 0.05, 0.95, 0.50, 0.05)
opacity = st.sidebar.slider("Overlay opacity", 0.1, 1.0, 0.5, 0.1)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Research and educational prototype. Results are not an agronomic "
    "or phytosanitary diagnosis."
)

# ---------- Main page ----------
st.title("Plant Disease Segmentation")
st.write(
    "Upload a leaf image. The model highlights the regions it considers "
    "diseased and reports the affected area."
)

checkpoint = Path(checkpoint_path)
if not checkpoint.exists():
    st.warning(
        f"No trained model found at `{checkpoint_path}`. "
        "Train the model with `src/train.py` first, or provide another path."
    )
    st.stop()

model, image_size, device = get_model(str(checkpoint), checkpoint.stat().st_mtime)

uploaded = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])
if uploaded is None:
    st.info("Upload an image to start.")
    st.stop()

image = Image.open(uploaded).convert("RGB")

with st.spinner("Analysing image..."):
    probabilities = predict_probabilities(model, image, image_size, device)

mask = probabilities >= threshold
overlay = make_overlay(image, mask, opacity=opacity)
mask_array = (mask.astype(np.uint8)) * 255

col1, col2, col3 = st.columns(3)
col1.subheader("Original")
col1.image(image, use_container_width=True)
col2.subheader("Predicted mask")
col2.image(mask_array, use_container_width=True)
col3.subheader("Overlay")
col3.image(overlay, use_container_width=True)

affected = float(mask.mean()) * 100
confidence = float(probabilities[mask].mean()) * 100 if mask.any() else 0.0

metric1, metric2, metric3 = st.columns(3)
metric1.metric("Affected area", f"{affected:.1f} %")
metric2.metric("Mean confidence (diseased pixels)", f"{confidence:.1f} %")
metric3.metric("Device", str(device))

st.download_button(
    "Download mask (PNG)",
    data=to_png_bytes(mask_array),
    file_name=f"{Path(uploaded.name).stem}_mask.png",
    mime="image/png",
)

# ---------- Optional comparison with a ground-truth mask ----------
with st.expander("Compare with a ground-truth mask (optional)"):
    truth_file = st.file_uploader(
        "Ground-truth mask (PNG)", type=["png"], key="truth"
    )
    if truth_file is not None:
        truth = Image.open(truth_file).resize(image.size, Image.Resampling.NEAREST)
        truth = np.array(truth) > 0

        intersection = np.logical_and(mask, truth).sum()
        union = np.logical_or(mask, truth).sum()
        total = mask.sum() + truth.sum()

        dice = (2 * intersection + 1e-6) / (total + 1e-6)
        iou = (intersection + 1e-6) / (union + 1e-6)

        c1, c2 = st.columns(2)
        c1.metric("Dice", f"{dice:.3f}")
        c2.metric("IoU", f"{iou:.3f}")
