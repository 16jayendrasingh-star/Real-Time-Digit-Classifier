<p align="center">
  <img src="assets/banner.svg" alt="Real-Time Digit Classifier — TensorFlow &amp; Gradio" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/Jayendra16/Real-Time-Digit-Classifier">
    <img src="https://img.shields.io/badge/Live_Demo-Hugging_Face_Space-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face Space">
  </a>
  <a href="https://tensorflow.org">
    <img src="https://img.shields.io/badge/TensorFlow-2.15+-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow">
  </a>
  <a href="https://gradio.app">
    <img src="https://img.shields.io/badge/Gradio-4.0+-F97316?style=for-the-badge&logo=gradio&logoColor=white" alt="Gradio">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge" alt="MIT License">
  </a>
</p>

---

## Overview

This project trains a two-block Conv2D + MaxPooling CNN on MNIST (~99% test accuracy) and serves real-time digit predictions through a Gradio sketchpad UI, deployed on [Hugging Face Spaces](https://huggingface.co/spaces/Jayendra16/Real-Time-Digit-Classifier).

### Solving Color-Space Domain Shift

MNIST images store **white digits on a black background**, whereas browser sketchpads output **black strokes on a white (or transparent) canvas**. Feeding raw sketchpad tensors straight into an MNIST-trained CNN causes misclassifications.

[`preprocess.py`](preprocess.py) handles this explicitly:
1. Composites transparent RGBA strokes onto a clean white canvas.
2. Converts to 8-bit grayscale (`"L"`).
3. Inverts pixel values with `PIL.ImageOps.invert` to match MNIST polarity.
4. Resizes to `28×28`, normalizes to `[0.0, 1.0]`, and reshapes to `(1, 28, 28, 1)`.

---

## Getting Started

### Option 1: Run Inference Locally (Pre-Trained Model)

```bash
git clone https://github.com/16jayendrasingh-star/Real-Time-Digit-Classifier.git
cd Real-Time-Digit-Classifier
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

`app.py` loads `mnist_cnn_model.keras` directly without retraining.

### Option 2: Train & Evaluate in Google Colab

1. Open [`main.ipynb`](main.ipynb) in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run all cells to train the CNN, generate training/validation curves, plot the test confusion matrix, and inspect misclassified samples.

---

## Project Structure

```
Real-Time-Digit-Classifier/
├── assets/banner.svg         # Repository header graphic
├── tests/test_preprocess.py  # Preprocessing invariant tests
├── app.py                    # Standalone Gradio inference server
├── preprocess.py             # Image normalization & polarity inversion
├── main.ipynb                # Model training, curves & confusion matrix
├── mnist_cnn_model.keras     # Saved Keras CNN weights
├── requirements.txt          # Full runtime & notebook dependencies
├── requirements-dev.txt      # Lightweight test & lint dependencies
└── LICENSE                   # MIT License
```

---

## Running Tests

```bash
pip install -r requirements-dev.txt
pytest -v
ruff check .
```

## License

Licensed under the [MIT License](LICENSE).
