
import torch
import torch.nn as nn


class DiceLoss(nn.Module):

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):

        probabilities = torch.sigmoid(logits)

        probabilities = probabilities.flatten(1)
        targets = targets.flatten(1)

        intersection = (probabilities * targets).sum(dim=1)

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            probabilities.sum(dim=1)
            + targets.sum(dim=1)
            + self.smooth
        )

        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits, targets):
        return self.bce(logits, targets) + self.dice(logits, targets)


def calculate_metrics(logits, targets, threshold=0.5):

    predictions = (torch.sigmoid(logits) >= threshold).float()

    predictions = predictions.flatten(1)
    targets = targets.flatten(1)

    intersection = (predictions * targets).sum(dim=1)
    union = (
        predictions.sum(dim=1)
        + targets.sum(dim=1)
        - intersection
    )

    dice = (2 * intersection + 1e-6) / (
        predictions.sum(dim=1) + targets.sum(dim=1) + 1e-6
    )

    iou = (intersection + 1e-6) / (union + 1e-6)

    return {
        "dice": dice.mean().item(),
        "iou": iou.mean().item()
    }
