"""Unit tests for MNIST sketchpad image preprocessing."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocess import preprocess_sketch


def test_preprocess_rejects_none_and_missing_composite():
    with pytest.raises(ValueError):
        preprocess_sketch(None)
    with pytest.raises(ValueError):
        preprocess_sketch({})


def test_preprocess_inverts_white_canvas_with_black_stroke():
    img = Image.new("RGB", (100, 100), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 20, 60, 80], fill=(0, 0, 0))

    tensor = preprocess_sketch(img)

    assert tensor.shape == (1, 28, 28, 1)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0
    # Background corners must be dark (~0.0), stroke center must be bright (~1.0)
    assert tensor[0, 0, 0, 0] == pytest.approx(0.0, abs=1e-4)
    assert tensor[0, 14, 14, 0] > 0.8


def test_preprocess_accepts_gradio_dict_and_rgba_transparency():
    rgba = Image.new("RGBA", (56, 56), color=(0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    draw.rectangle([20, 10, 36, 46], fill=(0, 0, 0, 255))

    tensor = preprocess_sketch({"composite": rgba})

    assert tensor.shape == (1, 28, 28, 1)
    assert tensor[0, 0, 0, 0] == pytest.approx(0.0, abs=1e-4)
    assert tensor[0, 14, 14, 0] > 0.8
