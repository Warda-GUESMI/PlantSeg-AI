# PlantSeg-AI

PlantSeg-AI is a PyTorch image-segmentation project for identifying diseased plant regions. It uses a U-Net model with a ResNet-18 encoder and an RGB plant image dataset organized into training, validation, and test splits.

## Features

- PyTorch dataset and mask loading
- U-Net binary segmentation model
- Dice loss and combined BCE/Dice loss
- Dice and IoU evaluation metrics
- Dataset and mask inspection utilities
- Visualization helpers

## Project Structure

```text
PlantSeg-AI/
├── data/plantseg/
│   ├── images/
│   ├── annotations/
│   ├── Metadata.csv
│   └── annotation_*.json
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── metrics.py
│   └── test_*.py
├── requirements.txt
└── .env.example
```

## Dataset Layout

The dataset loader expects this structure:

```text
data/plantseg/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── annotations/
    ├── train/
    ├── val/
    └── test/
```

Each image must have a PNG mask with the same filename stem. For example:

```text
images/train/leaf_001.jpg
annotations/train/leaf_001.png
```

Masks are resized to the selected image size and converted to a binary foreground mask.

## Installation

Python 3.10 or newer is recommended.

```powershell
cd "C:\Users\Warda Guesmi\Desktop\PlantSeg-AI"
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For CUDA-enabled PyTorch, install the build that matches your NVIDIA driver and CUDA toolkit from the official PyTorch instructions.

## Usage

Run scripts from the project root:

```powershell
python src/test_torch.py
python src/test_dataset.py
python src/test_model.py
python src/test_metrics.py
```

To use the dataset directly:

```python
from src.dataset import PlantSegDataset

dataset = PlantSegDataset(
    root_dir="data/plantseg",
    split="train",
    image_size=256,
)
```

## Security

- Never commit `.env` files, API keys, passwords, tokens, private keys, or certificates.
- Keep virtual environments, caches, local model checkpoints, logs, and generated reports out of version control.
- Review `git diff --cached` and run secret scanning before every push.
- Dataset licensing and redistribution terms must be checked in `data/plantseg/Metadata.csv`.

## Data Usage

The metadata currently includes CC-BY-NC entries. Confirm the applicable license for every dataset source before commercial use or redistribution.

## Reproducibility

Pin versions in `requirements.txt` for production or publication. Use the appropriate dataset split and a fixed random seed for reproducible experiments.
