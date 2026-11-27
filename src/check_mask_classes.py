
from pathlib import Path
from PIL import Image
import numpy as np

for split in ["train", "val", "test"]:
    mask_dir = Path("data/plantseg/annotations") / split

    single_class = 0
    multiple_classes = 0
    empty_masks = 0

    for path in mask_dir.glob("*.png"):
        mask = np.array(Image.open(path))
        labels = np.unique(mask)
        disease_labels = labels[labels != 0]

        if len(disease_labels) == 0:
            empty_masks += 1
        elif len(disease_labels) == 1:
            single_class += 1
        else:
            multiple_classes += 1

    print(f"\n--- {split.upper()} ---")
    print("Une seule classe :", single_class)
    print("Plusieurs classes :", multiple_classes)
    print("Masques vides :", empty_masks)
