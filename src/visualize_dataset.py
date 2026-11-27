
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import random

base = Path("data/plantseg")
image_dir = base / "images/train"
mask_dir = base / "annotations/train"

files = list(image_dir.glob("*.jpg"))
selected = random.sample(files, 3)

fig, axes = plt.subplots(3, 3, figsize=(15, 12))

for i, image_path in enumerate(selected):
    mask_path = mask_dir / (image_path.stem + ".png")

    image = np.array(Image.open(image_path).convert("RGB"))
    mask = np.array(Image.open(mask_path))

    colored = np.zeros_like(image)
    colored[mask > 0] = [255, 0, 0]

    overlay = (
        image * 0.6 + colored * 0.4
    ).clip(0, 255).astype(np.uint8)

    axes[i, 0].imshow(image)
    axes[i, 0].set_title("Image originale")

    axes[i, 1].imshow(mask, cmap="gray")
    axes[i, 1].set_title("Masque")

    axes[i, 2].imshow(overlay)
    axes[i, 2].set_title("Superposition")

    for ax in axes[i]:
        ax.axis("off")

    print(image_path.name, "Valeurs :", np.unique(mask))

plt.tight_layout()
plt.show()
