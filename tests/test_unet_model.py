import torch

from model import build_model


def test_output_has_one_channel_and_same_size_as_input():
    model = build_model().eval()

    with torch.no_grad():
        output = model(torch.zeros(2, 3, 64, 64))

    assert output.shape == (2, 1, 64, 64)
