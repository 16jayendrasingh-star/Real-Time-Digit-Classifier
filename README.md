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
  <a href="https://github.com/16jayendrasingh-star/Real-Time-Digit-Classifier/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/16jayendrasingh-star/Real-Time-Digit-Classifier/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI" alt="CI Status">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge" alt="MIT License">
  </a>
</p>

<p align="center">
  <strong>Draw a digit in the browser. Get live CNN class probabilities in one command.</strong>
</p>

```bash
pip install -r requirements.txt && python app.py
```

---

## Results (MNIST Test Set, 10,000 Images)

Numbers taken directly from the executed run in [`main.ipynb`](main.ipynb) (2× `Conv2D + MaxPooling2D` → `Dense(128)` → `Softmax(10)`):

| Metric | Value | Notes |
| :--- | :---: | :--- |
| Training set | 60,000 | `(28, 28, 1)` normalized to `[0, 1]` |
| Validation accuracy (epoch 3, initial pass) | **99.05 %** | `val_loss: 0.0290` |
| Peak validation accuracy (continuation epoch 3 / total 6) | **99.20 %** | `val_loss: 0.0254` |
| Final test accuracy (total epoch 8) | **99.12 %** | `test_loss: 0.0303` (slight overfit vs. epoch 6) |
| Final training accuracy (total epoch 8) | **99.54 %** | `train_loss: 0.0132` |

> **Note:** In [`main.ipynb`](main.ipynb), Cell 3 continues training the same `model` instance for 5 additional epochs (8 total) to record history curves—the print message says `"Training a fresh model"` despite continuing existing weights.

<table>
  <tr>
    <td width="58%" align="center">
      <img src="assets/training_curves.png" alt="Training and validation accuracy and loss curves" width="100%"><br>
      <sub>Accuracy &amp; loss across the 5-epoch continuation run</sub>
    </td>
    <td width="42%" align="center">
      <img src="assets/confusion_matrix.png" alt="MNIST test confusion matrix" width="100%"><br>
      <sub>Confusion matrix on 10,000 held-out test images</sub>
    </td>
  </tr>
</table>

### Error Analysis

<p align="center">
  <img src="assets/misclassified_examples.png" alt="First 10 misclassified MNIST test digits" width="100%"><br>
  <sub>First 10 misclassified test digits (true vs. predicted label)</sub>
</p>

---

## The Bug → The Fix (Color-Space Domain Shift)

A model that hits **99%+** on MNIST test arrays fails completely when fed raw browser sketchpad drawings:

- **The problem:** MNIST stores **white ink on a black background**. Gradio's sketchpad outputs **black strokes on a white (or transparent RGBA) canvas**, blinding the CNN at inference time.
- **The fix ([`preprocess.py`](preprocess.py)):** Composite RGBA transparency onto white → convert to grayscale (`"L"`) → invert pixel polarity with `PIL.ImageOps.invert` → resize to `28×28` → normalize `float32` to `[0.0, 1.0]` → reshape to `(1, 28, 28, 1)`.
- **Verified:** [`tests/test_preprocess.py`](tests/test_preprocess.py) checks polarity inversion, RGBA transparency, Gradio dict payloads, shape, dtype, and invalid-input errors.

---

## Quickstart & Structure

### Inference (Pre-Trained Model)

`app.py` loads `mnist_cnn_model.keras` directly without retraining:

```bash
git clone https://github.com/16jayendrasingh-star/Real-Time-Digit-Classifier.git
cd Real-Time-Digit-Classifier
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

### Training & Evaluation (Google Colab)

Open [`main.ipynb`](main.ipynb) in Colab, select **Runtime → Change runtime type → T4 GPU**, and run all cells.

### Repository Layout

```
Real-Time-Digit-Classifier/
├── assets/                   # Header banner + extracted notebook evaluation plots
├── tests/test_preprocess.py  # Preprocessing invariant tests (pytest)
├── app.py                    # Standalone Gradio inference server
├── preprocess.py             # Normalization & polarity-inversion pipeline
├── main.ipynb                # Executed training notebook & error analysis
├── mnist_cnn_model.keras     # Saved Keras CNN weights
├── requirements.txt          # Full runtime & notebook dependencies
├── requirements-dev.txt      # Lightweight test & lint dependencies
└── LICENSE                   # MIT License
```

## Testing & Linting

```bash
pip install -r requirements-dev.txt
pytest -v
ruff check .
```

## Limitations

- Single-digit centered input only (no bounding-box cropping or deskewing, so off-center/tiny strokes can degrade accuracy).
- Continuation training in Cell 3 slightly overfits after epoch 6 (`val_loss` rises from `0.0254` to `0.0303`).

## License

Licensed under the [MIT License](LICENSE).
