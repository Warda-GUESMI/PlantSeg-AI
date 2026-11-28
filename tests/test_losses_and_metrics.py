import pytest
import torch

from metrics import CombinedLoss, DiceLoss, calculate_metrics


def make_targets():
    targets = torch.zeros(2, 1, 8, 8)
    targets[:, :, 2:6, 2:6] = 1
    return targets


def perfect_logits(targets):
    return (targets * 2 - 1) * 20.0


def test_perfect_prediction_scores_one():
    targets = make_targets()
    result = calculate_metrics(perfect_logits(targets), targets)

    assert result["dice"] == pytest.approx(1.0, abs=1e-3)
    assert result["iou"] == pytest.approx(1.0, abs=1e-3)


def test_inverted_prediction_scores_zero():
    targets = make_targets()
    result = calculate_metrics(-perfect_logits(targets), targets)

    assert result["dice"] == pytest.approx(0.0, abs=1e-3)
    assert result["iou"] == pytest.approx(0.0, abs=1e-3)


def test_dice_loss_is_low_for_perfect_prediction():
    targets = make_targets()
    loss = DiceLoss()(perfect_logits(targets), targets)

    assert loss.item() < 1e-3


def test_combined_loss_is_higher_for_a_worse_prediction():
    targets = make_targets()
    criterion = CombinedLoss()

    good = criterion(perfect_logits(targets), targets)
    bad = criterion(-perfect_logits(targets), targets)

    assert good.dim() == 0
    assert torch.isfinite(good) and torch.isfinite(bad)
    assert bad.item() > good.item()
