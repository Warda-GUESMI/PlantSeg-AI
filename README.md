# PlantSeg-AI

Semantic segmentation of diseased regions in plant leaf images, with a web interface built with Streamlit.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c)
![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-In%20development-orange)

## Overview

PlantSeg-AI locates diseased areas on plant leaves at pixel level. Given an RGB image of a leaf, the model produces a binary mask that separates the diseased regions from healthy tissue and background.

The project covers the whole workflow: data loading, model training, evaluation, and an interactive web application to try the model on new images.

## Features

- **Segmentation model:** U-Net with a ResNet-18 encoder, built on `segmentation_models_pytorch`, with optional ImageNet-pretrained weights.
- **Training pipeline:** combined BCE and Dice loss, AdamW optimizer, learning-rate scheduling, random flip augmentation, early stopping, automatic saving of the best model, and the ability to stop and resume a run.
- **Evaluation:** Dice coefficient and Intersection over Union (IoU) on the validation and test splits.
- **Web application:** upload a leaf image, view the predicted mask and an overlay, adjust the detection threshold and download the mask.
- **Tests:** unit tests for the metrics, the data loader, the model and the inference code.
- **Dataset tools:** scripts to inspect masks, analyse labels and visualize samples.

## Web Application

The Streamlit interface (`app.py`) lets you test a trained model without writing any code:

- Upload a JPG or PNG image of a leaf.
- See the original image, the predicted mask and an overlay side by side.
- Adjust the detection threshold and the overlay opacity.
- Read the percentage of leaf area flagged as diseased and the mean model confidence.
- Download the predicted mask as a PNG file.
- Optionally upload a ground-truth mask to compute Dice and IoU for that image.

The application loads the model from `checkpoints/best_model.pth` and reloads it automatically when the file changes.

## Technical Approach

| Component | Choice |
|---|---|
| Task | Binary semantic segmentation (background vs. disease) |
| Architecture | U-Net |
| Encoder | ResNet-18 (random or ImageNet initialisation) |
| Input | RGB images, resized to a configurable square size |
| Output | Single-channel logits, thresholded to a binary mask |
| Loss | Binary cross-entropy with logits + Dice loss |
| Optimizer | AdamW with learning-rate reduction on plateau |
| Augmentation | Random horizontal and vertical flips |
| Metrics | Dice, IoU |

Images are resized with bilinear interpolation and masks with nearest-neighbour interpolation to preserve label integrity. Any non-zero mask value is treated as the disease class. Mixed-precision training is used automatically when a GPU is available.

## Results

First results, obtained with a short proof-of-concept run:

| Split | Dice | IoU |
|---|---|---|
| Validation | 0.516 | 0.391 |
| Test | 0.521 | 0.395 |

Training setup for this run: ImageNet-pretrained ResNet-18 encoder, images resized to 128 x 128, batch size 8, 2 epochs, fixed seed (42), trained on a CPU. The scores are measured on the best model, selected by validation Dice. Validation and test scores are close, which suggests the model is not overfitting at this stage.

These numbers come from a very short training run and should be seen as a baseline. Validation Dice went from 0.23 after the first epoch to 0.52 after the second, so longer training and a higher resolution are expected to improve the results. Small and scattered lesions are the most difficult cases at 128 x 128.

## Project Structure

```text
PlantSeg-AI/
├── app.py                  # Streamlit web application
├── data/plantseg/          # Dataset (images, annotations, metadata)
├── checkpoints/            # Trained model and results (not tracked by git)
├── src/
│   ├── train.py            # Training and evaluation script
│   ├── inference.py        # Model loading, prediction and overlay
│   ├── dataset.py          # PlantSegDataset
│   ├── model.py            # U-Net model builder
│   ├── metrics.py          # Dice loss, combined loss, Dice / IoU metrics
│   ├── analyze_labels.py   # Label statistics
│   ├── check_mask_classes.py
│   ├── inspect_masks.py
│   ├── visualize_dataset.py
│   └── test_*.py           # Sanity-check scripts for each component
├── tests/                  # Unit tests (pytest)
├── requirements.txt
├── LICENSE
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

The current setup uses 5,367 training images and 846 validation images. For example, the image `images/train/leaf_001.jpg` is paired with the mask `annotations/train/leaf_001.png`. The loader raises an explicit error if an image has no matching mask.

### Dataset licensing

The dataset metadata (`data/plantseg/Metadata.csv`) includes entries under the **CC-BY-NC** license. Check the license of every data source before any commercial use or redistribution. The MIT license of this repository applies to the source code only, not to the data.

## Getting Started

1. Use Python 3.10 or newer and create an isolated virtual environment.
2. Install the dependencies listed in `requirements.txt`.
3. For GPU training, install the PyTorch build that matches your CUDA version, following the official PyTorch documentation.
4. Place the dataset in `data/plantseg/` using the layout described above.
5. Train the model with `src/train.py`. Image size, number of epochs, batch size and learning rate can be set with its options, and a flag enables ImageNet-pretrained weights. The best model is saved in `checkpoints/`.
6. A run can be stopped at any time. The best model so far is kept, the test scores are computed, and a resume option continues from the saved model.
7. Start the web application by running `app.py` with Streamlit, then open the local address shown in the terminal.

Training on a CPU is slow. A smaller image size and fewer epochs make it practical, while a GPU (for example on Google Colab or Kaggle) gives better results in much less time.

## Limitations

- The model performs binary segmentation only. It does not identify the type of disease.
- Small and scattered lesions are hard to detect, especially at low image resolution.
- The current results come from a short run on a CPU at reduced resolution.
- Performance depends on the training resolution, the number of epochs and the quality of the annotations.
- This is a research and educational prototype. Its output is not an agronomic or phytosanitary diagnosis.

## Roadmap

- [x] Dataset loader with mask validation
- [x] U-Net model with ResNet-18 encoder
- [x] Dice and BCE + Dice losses
- [x] Dice and IoU metrics
- [x] Training loop with augmentation, early stopping, checkpointing and resume
- [x] Optional ImageNet-pretrained encoder
- [x] Inference module
- [x] Streamlit web application
- [x] Unit tests
- [x] First baseline results
- [ ] Longer training at higher resolution on a GPU
- [ ] Example predictions in the documentation
- [ ] Continuous integration
- [ ] Multi-class segmentation by disease type

## Security and Good Practices

- Never commit `.env` files, API keys, tokens, passwords or certificates.
- Keep virtual environments, caches, checkpoints and logs out of version control.
- Review staged changes before every push.

## License

The source code is released under the MIT License. See the `LICENSE` file for details.

## Author

**Warda Guesmi**
