
import torch
from torch.utils.data import DataLoader

from dataset import PlantSegDataset

dataset = PlantSegDataset(
    root_dir="data/plantseg",
    split="train",
    image_size=256
)

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)

images, masks = next(iter(loader))

print("Nombre d'images :", len(dataset))
print("Forme des images :", images.shape)
print("Forme des masques :", masks.shape)
print("Valeurs des masques :", torch.unique(masks))
print("Type des images :", images.dtype)
print("Type des masques :", masks.dtype)
