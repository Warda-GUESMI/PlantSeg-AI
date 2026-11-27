
import torch
from metrics import CombinedLoss, calculate_metrics

logits = torch.randn(2, 1, 256, 256)
targets = torch.randint(0, 2, (2, 1, 256, 256)).float()

criterion = CombinedLoss()

loss = criterion(logits, targets)
scores = calculate_metrics(logits, targets)

print("Loss :", loss.item())
print("Dice :", scores["dice"])
print("IoU :", scores["iou"])
print("Test des métriques réussi !")
