
from pathlib import Path
from PIL import Image
import numpy as np
import random

mask_dir = Path("data/plantseg/annotations/train")
mask_files = list(mask_dir.glob("*.png"))

selected = random.sample(mask_files, min(10, len(mask_files)))

for path in selected:
    mask = np.array(Image.open(path))
    values, counts = np.unique(mask, return_counts=True)

    print(f"\n{path.name}")
    print("Valeurs :", values.tolist())
    print("Pixels :", counts.tolist())
