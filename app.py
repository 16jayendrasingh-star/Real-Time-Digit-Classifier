"""Standalone Gradio web app using the pre-trained MNIST CNN model."""

from pathlib import Path
from typing import Any

import gradio as gr
import tensorflow as tf

from preprocess import preprocess_sketch

MODEL_PATH = Path(__file__).resolve().with_name("mnist_cnn_model.keras")


def load_digit_model(model_path: Path = MODEL_PATH) -> tf.keras.Model:
    """Load the saved Keras CNN classifier from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Pre-trained model not found at {model_path}. "
            "Run main.ipynb to train and export mnist_cnn_model.keras."
        )
    return tf.keras.models.load_model(model_path)


def create_predictor(model: tf.keras.Model):
    """Build a Gradio prediction callback bound to a loaded Keras model."""

    def predict_digit(sketchpad_image: Any) -> dict[str, float]:
        if sketchpad_image is None:
            return {}
        tensor = preprocess_sketch(sketchpad_image)
        probs = model.predict(tensor, verbose=0)[0]
        return {str(i): float(probs[i]) for i in range(10)}

    return predict_digit


def build_interface(model: tf.keras.Model) -> gr.Interface:
    """Construct the Gradio Sketchpad interface."""
    return gr.Interface(
        fn=create_predictor(model),
        inputs=gr.Sketchpad(type="pil", label="Draw a single digit (0-9)"),
        outputs=gr.Label(num_top_classes=3, label="Predictions"),
        title="TensorFlow Real-Time Digit Classifier",
        description="Draw a digit (0–9) to classify it using a CNN trained on MNIST.",
    )


def main() -> None:
    model = load_digit_model()
    build_interface(model).launch()


if __name__ == "__main__":
    main()
