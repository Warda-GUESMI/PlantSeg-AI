"""Inference helpers shared by scripts and the Streamlit app."""

import numpy as np
import torch
from PIL import Image

from model import build_model


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint_path, device=None):
    """Load a trained model. Returns (model, image_size, device)."""

    device = device or get_device()
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = build_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    return model, int(checkpoint.get("image_size", 256)), device


@torch.no_grad()
def predict_probabilities(model, image, image_size, device):
    """Return a float map in [0, 1] with the same size as the input image."""

    original_size = image.size  # (width, height)

    resized = image.convert("RGB").resize(
        (image_size, image_size), Image.Resampling.BILINEAR
    )
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)

    probabilities = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()

    probability_image = Image.fromarray(probabilities.astype(np.float32))
    probability_image = probability_image.resize(
        original_size, Image.Resampling.BILINEAR
    )

    return np.clip(np.asarray(probability_image), 0.0, 1.0)


def make_overlay(image, mask, color=(255, 0, 0), opacity=0.5):
    """Blend a colour over the masked pixels of the image."""

    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    overlay = base.copy()
    colour = np.array(color, dtype=np.float32)

    overlay[mask] = (1.0 - opacity) * base[mask] + opacity * colour

    return Image.fromarray(overlay.astype(np.uint8))
