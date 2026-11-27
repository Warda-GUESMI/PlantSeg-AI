
import torch

from model import build_model

# Utilisation du CPU
device = torch.device("cpu")

# Construction du modèle
model = build_model().to(device)

# Image fictive de test
x = torch.rand(2, 3, 256, 256).to(device)

# Prédiction
with torch.no_grad():
    output = model(x)

print("Architecture :", model.__class__.__name__)
print("Entrée :", x.shape)
print("Sortie :", output.shape)
print("Nombre de paramètres :",
      sum(p.numel() for p in model.parameters()))

print("Test U-Net réussi !")
