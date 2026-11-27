# PlantSeg-AI

Semantic segmentation of diseased regions in plant leaf images, built with PyTorch.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c)
![Status](https://img.shields.io/badge/Status-In%20development-orange)

## Overview

PlantSeg-AI is a computer vision project that locates diseased areas on plant leaves at pixel level. Given an RGB image of a plant, the model produces a binary mask separating healthy tissue and background from diseased regions.

The project provides the building blocks of a segmentation pipeline: data loading, model definition, loss functions, evaluation metrics and dataset inspection tools. It is designed as a clean and reproducible foundation for experiments in plant disease analysis.

## Key Features

- **Model:** U-Net architecture with a ResNet-18 encoder, built on `segmentation_models_pytorch`.
- **Data pipeline:** custom PyTorch `Dataset` with image and mask pairing, validation of missing masks, resizing and binarization.
- **Loss functions:** Dice loss and a combined BCE + Dice loss, suited to imbalanced segmentation tasks.
- **Metrics:** Dice coefficient and Intersection over Union (IoU), computed per sample.
- **Tooling:** utilities for mask inspection, label analysis and dataset visualization.

## Technical Approach

| Component | Choice |
|---|---|
| Task | Binary semantic segmentation (background vs. disease) |
| Architecture | U-Net |
| Encoder | ResNet-18 |
| Input | RGB images, resized to a configurable square size (default 256 px) |
| Output | Single-channel logits, thresholded to a binary mask |
| Loss | Binary cross-entropy with logits + Dice loss |
| Metrics | Dice, IoU |

Images are resized with bilinear interpolation and masks with nearest-neighbour interpolation to preserve label integrity. Any non-zero mask value is treated as the disease class.

## Project Structure

```text
PlantSeg-AI/
├── data/plantseg/          # Dataset (images, annotations, metadata)
├── src/
│   ├── dataset.py          # PlantSegDataset
│   ├── model.py            # U-Net model builder
│   ├── metrics.py          # Dice loss, combined loss, Dice / IoU metrics
│   ├── analyze_labels.py   # Label statistics
│   ├── check_mask_classes.py
│   ├── inspect_masks.py
│   ├── visualize_dataset.py
│   └── test_*.py           # Sanity checks for each component
├── requirements.txt
└── .env.example
```

## Dataset

The loader expects the dataset to be organized into training, validation and test splits, with one PNG mask per image sharing the same filename:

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

For example, the image `images/train/leaf_001.jpg` is paired with the mask `annotations/train/leaf_001.png`. The loader raises an explicit error if an image has no matching mask.

### Licensing

The dataset metadata (`data/plantseg/Metadata.csv`) includes entries under the **CC-BY-NC** license. Verify the license of every data source before any commercial use or redistribution.

## Getting Started

1. Use Python 3.10 or newer and create an isolated virtual environment.
2. Install the dependencies listed in `requirements.txt`.
3. For GPU training, install the PyTorch build matching your CUDA version, following the official PyTorch documentation.
4. Place the dataset in `data/plantseg/` using the layout described above.
5. Run the sanity-check scripts in `src/` to validate your environment, dataset, model and metrics.

## Roadmap

- [x] Dataset loader with mask validation
- [x] U-Net model with ResNet-18 encoder
- [x] Dice and BCE + Dice losses
- [x] Dice and IoU metrics
- [ ] Training and validation loop
- [ ] Data augmentation
- [ ] Pretrained encoder weights
- [ ] Experiment tracking and published results
- [ ] Inference script and example predictions
- [ ] Automated tests and continuous integration

## Reproducibility

For reliable experiments, pin dependency versions, use a fixed random seed and keep training, validation and test splits strictly separate.

## Security and Good Practices

- Never commit `.env` files, API keys, tokens, passwords or certificates.
- Keep virtual environments, caches, checkpoints and logs out of version control.
- Review staged changes and run secret scanning before every push.

## License

No license has been specified for the source code yet. Add a `LICENSE` file to define the terms of use and contribution.

## Author

**Warda Guesmi**
