
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class PlantSegDataset(Dataset):

    def __init__(self, root_dir, split="train", image_size=256):

        self.root_dir = Path(root_dir)
        self.image_dir = self.root_dir / "images" / split
        self.mask_dir = self.root_dir / "annotations" / split
        self.image_size = image_size

        self.image_paths = sorted(self.image_dir.glob("*.jpg"))

        if not self.image_paths:
            raise RuntimeError(f"Aucune image trouvée dans {self.image_dir}")

        for image_path in self.image_paths:
            mask_path = self.mask_dir / f"{image_path.stem}.png"

            if not mask_path.exists():
                raise FileNotFoundError(f"Masque absent : {mask_path}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):

        image_path = self.image_paths[index]
        mask_path = self.mask_dir / f"{image_path.stem}.png"

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)

        # Redimensionnement
        image = image.resize(
            (self.image_size, self.image_size),
            Image.Resampling.BILINEAR
        )

        mask = mask.resize(
            (self.image_size, self.image_size),
            Image.Resampling.NEAREST
        )

        # Conversion en tableaux NumPy
        image = np.array(image, dtype=np.float32) / 255.0
        mask = np.array(mask, dtype=np.uint8)

        # Binarisation : fond = 0, maladie = 1
        mask = (mask > 0).astype(np.float32)

        # Conversion en tenseurs PyTorch
        image = torch.from_numpy(image).permute(2, 0, 1)
        mask = torch.from_numpy(mask).unsqueeze(0)

        return image, mask
