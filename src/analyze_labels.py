
from pathlib import Path
from PIL import Image
import numpy as np

mask_dir = Path("data/plantseg/annotations/train")

all_values = set()

for path in mask_dir.glob("*.png"):
    mask = np.array(Image.open(path))
    all_values.update(np.unique(mask).tolist())

print("Nombre de valeurs différentes :", len(all_values))
print("Valeurs trouvées :")
print(sorted(all_values))
