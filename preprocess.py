"""Image preprocessing utilities for MNIST-compatible handwritten digit inference."""

from typing import Any

import numpy as np
from PIL import Image, ImageOps


def preprocess_sketch(sketchpad_image: Any) -> np.ndarray:
    """Convert a Gradio sketchpad payload or PIL image into a (1, 28, 28, 1) tensor.

    Gradio's sketchpad draws dark ink on a light/white canvas, whereas MNIST
    expects white ink on a black background (values in [0.0, 1.0]).
    """
    if sketchpad_image is None:
        raise ValueError("Input sketch cannot be None.")

    raw = (
        sketchpad_image.get("composite")
        if isinstance(sketchpad_image, dict)
        else sketchpad_image
    )
    if raw is None:
        raise ValueError("Sketchpad payload does not contain an image.")

    if isinstance(raw, np.ndarray):
        img = Image.fromarray(raw)
    elif isinstance(raw, Image.Image):
        img = raw
    else:
        raise TypeError(f"Unsupported image type: {type(raw).__name__}")

    # Composite transparent canvas onto a white background before RGB/grayscale conversion
    if img.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img.convert("RGBA")).convert("RGB")
    else:
        img = img.convert("RGB")

    gray = img.convert("L")
    inverted = ImageOps.invert(gray)
    resized = inverted.resize((28, 28))

    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=(0, -1))
