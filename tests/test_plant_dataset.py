import numpy as np
import pytest
import torch
from PIL import Image

from dataset import PlantSegDataset


def make_sample(root, split, name, mask_value=255, with_mask=True):
    image_dir = root / "images" / split
    mask_dir = root / "annotations" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    image = np.full((40, 60, 3), 120, dtype=np.uint8)
    Image.fromarray(image).save(image_dir / f"{name}.jpg")

    if with_mask:
        mask = np.zeros((40, 60), dtype=np.uint8)
        mask[10:20, 10:30] = mask_value
        Image.fromarray(mask).save(mask_dir / f"{name}.png")


def test_samples_have_expected_shapes_and_ranges(tmp_path):
    make_sample(tmp_path, "train", "leaf_1")
    make_sample(tmp_path, "train", "leaf_2")

    dataset = PlantSegDataset(str(tmp_path), "train", 32)
    image, mask = dataset[0]

    assert len(dataset) == 2
    assert image.shape == (3, 32, 32)
    assert mask.shape == (1, 32, 32)
    assert 0.0 <= image.min().item() <= image.max().item() <= 1.0


def test_masks_are_binary(tmp_path):
    make_sample(tmp_path, "train", "leaf_1", mask_value=3)

    dataset = PlantSegDataset(str(tmp_path), "train", 32)
    _, mask = dataset[0]

    assert set(torch.unique(mask).tolist()) <= {0.0, 1.0}
    assert mask.sum().item() > 0


def test_missing_mask_raises_an_error(tmp_path):
    make_sample(tmp_path, "train", "leaf_1", with_mask=False)

    dataset = PlantSegDataset(str(tmp_path), "train", 32)

    with pytest.raises(FileNotFoundError):
        dataset[0]


def test_empty_split_raises_an_error(tmp_path):
    with pytest.raises(RuntimeError):
        PlantSegDataset(str(tmp_path), "train", 32)
