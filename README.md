# Encoder-Decoder Model for Image Denoising

A convolutional **Encoder-Decoder autoencoder** built with **TensorFlow / Keras** to remove Gaussian noise from grayscale images.

## Overview

This project implements an Encoder-Decoder CNN that learns to reconstruct clean images from noisy grayscale inputs. The encoder compresses the noisy image into a compact latent representation, and the decoder reconstructs the denoised output from it.

## Features

- Real paired image folder support (`clean_images/` + `noisy_images/`)
- Pillow-based image loader at **128×128** resolution
- `sklearn.model_selection.train_test_split` (80/20 split)
- Deeper Encoder architecture: **32 → 64 filters**
- Auto-generates a paired MNIST dataset if no custom images are found
- Saves comparison grid and training curves as PNG files

## Model Architecture

```
Input (128x128x1)

ENCODER
  Conv2D(32, 3x3, relu)   ->  (128, 128, 32)
  MaxPooling2D(2x2)        ->  ( 64,  64, 32)
  Conv2D(64, 3x3, relu)   ->  ( 64,  64, 64)
  MaxPooling2D(2x2)        ->  ( 32,  32, 64)  <- Latent Space

DECODER
  Conv2D(64, 3x3, relu)   ->  ( 32,  32, 64)
  UpSampling2D(2x2)        ->  ( 64,  64, 64)
  Conv2D(32, 3x3, relu)   ->  ( 64,  64, 32)
  UpSampling2D(2x2)        ->  (128, 128, 32)
  Conv2D( 1, 3x3, sigmoid) ->  (128, 128,  1)

Output (128x128x1)  <- reconstructed clean image
```

## Dataset

Place your own images in:
```
clean_images/   <- original grayscale images
noisy_images/   <- corresponding noisy images (same filenames with "noisy_" prefix)
```

If these folders are missing, the script **automatically downloads MNIST** and generates 200 paired 128×128 PNG images.

## Installation

```bash
pip install tensorflow matplotlib scikit-learn pillow
```

## Usage

```bash
python image_denoising.py
```

### Output Files

| File | Description |
|---|---|
| `denoising_results.png` | 3-row comparison: Noisy / Original / Reconstructed |
| `training_curves.png` | MSE & MAE learning curves per epoch |

## Results

| Metric | Value |
|---|---|
| Test MSE | 0.10129 |
| Test MAE | 0.12432 |

## Output Preview

**Row 1:** Noisy Input &nbsp; | &nbsp; **Row 2:** Original (Clean) &nbsp; | &nbsp; **Row 3:** Reconstructed

![Denoising Results](denoising_results.png)

![Training Curves](training_curves.png)

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- scikit-learn
- Pillow (PIL)

## Loss Function

**Mean Squared Error (MSE)** — directly penalises per-pixel reconstruction error between the noisy input and clean target.
