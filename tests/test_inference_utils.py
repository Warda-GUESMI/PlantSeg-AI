import numpy as np
import torch
from PIL import Image

from inference import make_overlay, predict_probabilities
from model import build_model


def test_overlay_changes_only_masked_pixels():
    image = Image.fromarray(np.full((20, 30, 3), 100, dtype=np.uint8))
    mask = np.zeros((20, 30), dtype=bool)
    mask[5:10, 5:10] = True

    result = np.asarray(make_overlay(image, mask, color=(255, 0, 0), opacity=0.5))

    assert result.shape == (20, 30, 3)
    assert (result[~mask] == 100).all()
    assert (result[mask][:, 0] > 100).all()
    assert (result[mask][:, 1] < 100).all()


def test_probabilities_match_input_size_and_range():
    model = build_model().eval()
    pixels = np.random.randint(0, 255, (40, 50, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)

    probabilities = predict_probabilities(model, image, 64, torch.device("cpu"))

    assert probabilities.shape == (40, 50)
    assert probabilities.min() >= 0.0
    assert probabilities.max() <= 1.0
