"""
tests/test_app_utils.py — Unit Tests for Streamlit App Utilities (Phase 10)
===========================================================================
Tests app/utils.py covering:
- Relative-path model discovery (Phase 7/8 baseline + Phase 9 optimized compatibility)
- Model loading and missing-file / invalid-shape error handling
- RGB, RGBA, and grayscale image decoding & 28x28 float32 normalization
- Optional background inversion toggle (never applied automatically)
- Invalid and corrupted upload handling
- End-to-end prediction output structure and class mapping
"""

import io
import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.utils import (
    LABEL_NAMES,
    ORDERED_CLASS_NAMES,
    discover_available_models,
    load_keras_model,
    predict_fashion_item,
    preprocess_image,
)
from src.model_cnn import build_cnn_model
from src.model_dnn import build_dnn_model


def _make_image_bytes(mode: str, size=(64, 48), color=128, fmt="PNG") -> bytes:
    """Helper to create in-memory encoded image bytes for RGB, RGBA, or L."""
    if mode == "RGB":
        fill = (200, 100, 50) if isinstance(color, int) else color
    elif mode == "RGBA":
        fill = (200, 100, 50, 180) if isinstance(color, int) else color
    else:
        fill = color if isinstance(color, int) else 128

    img = Image.new(mode, size, color=fill)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class TestAppUtils(unittest.TestCase):
    """Unit tests for app/utils.py."""

    def test_preprocess_rgb_rgba_and_grayscale(self):
        """Verify RGB, RGBA, and grayscale images preprocess to 28x28 float32 in [0, 1]."""
        for mode in ("RGB", "RGBA", "L"):
            raw_bytes = _make_image_bytes(mode, size=(50, 70))

            cnn_in, preview_cnn, orig_pil = preprocess_image(raw_bytes, model_type="cnn")
            self.assertEqual(cnn_in.shape, (1, 28, 28, 1))
            self.assertEqual(cnn_in.dtype, np.float32)
            self.assertEqual(preview_cnn.shape, (28, 28))
            self.assertGreaterEqual(float(cnn_in.min()), 0.0)
            self.assertLessEqual(float(cnn_in.max()), 1.0)
            self.assertEqual(orig_pil.size, (50, 70))

            dnn_in, preview_dnn, _ = preprocess_image(raw_bytes, model_type="dnn")
            self.assertEqual(dnn_in.shape, (1, 784))
            self.assertEqual(dnn_in.dtype, np.float32)
            self.assertEqual(preview_dnn.shape, (28, 28))

    def test_background_inversion_is_opt_in_only(self):
        """Verify brightness inversion is applied only when invert=True."""
        bright_bytes = _make_image_bytes("L", size=(28, 28), color=255)

        normal_in, normal_2d, _ = preprocess_image(bright_bytes, model_type="cnn", invert=False)
        inverted_in, inverted_2d, _ = preprocess_image(bright_bytes, model_type="cnn", invert=True)

        self.assertAlmostEqual(float(normal_2d.mean()), 1.0, places=5)
        self.assertAlmostEqual(float(inverted_2d.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(normal_in.mean()), 1.0, places=5)
        self.assertAlmostEqual(float(inverted_in.mean()), 0.0, places=5)

    def test_invalid_and_corrupted_uploads_raise_value_error(self):
        """Verify empty, None, corrupted bytes, and missing paths raise ValueError."""
        with self.assertRaises(ValueError):
            preprocess_image(None, model_type="cnn")

        with self.assertRaises(ValueError):
            preprocess_image(b"", model_type="cnn")

        with self.assertRaises(ValueError):
            preprocess_image(b"not-a-valid-image-stream", model_type="cnn")

        with self.assertRaises(ValueError):
            preprocess_image("nonexistent_file_12345.png", model_type="cnn")

        with self.assertRaises(ValueError):
            preprocess_image(_make_image_bytes("L"), model_type="invalid_arch")

    def test_model_discovery_priority_and_empty_dir(self):
        """Verify model discovery finds baseline models and detects Phase 9 optimized models."""
        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertEqual(discover_available_models(tmpdir), {})

            ckpt_dir = os.path.join(tmpdir, "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)

            # Create dummy non-empty files for baseline discovery
            cnn_best = os.path.join(ckpt_dir, "cnn_best.keras")
            dnn_final = os.path.join(tmpdir, "dnn_model.keras")
            with open(cnn_best, "wb") as f:
                f.write(b"dummy-cnn")
            with open(dnn_final, "wb") as f:
                f.write(b"dummy-dnn")

            found = discover_available_models(tmpdir)
            self.assertIn("cnn_baseline", found)
            self.assertIn("dnn_baseline", found)
            self.assertNotIn("cnn_optimized", found)
            self.assertEqual(found["cnn_baseline"]["filename"], "cnn_best.keras")
            self.assertEqual(found["dnn_baseline"]["filename"], "dnn_model.keras")

            # Add Phase 9 optimized model and verify compatibility
            opt_path = os.path.join(tmpdir, "cnn_optimised.keras")
            with open(opt_path, "wb") as f:
                f.write(b"dummy-opt")
            found_with_opt = discover_available_models(tmpdir)
            self.assertIn("cnn_optimized", found_with_opt)
            self.assertEqual(found_with_opt["cnn_optimized"]["filename"], "cnn_optimised.keras")

    def test_missing_model_file_raises_file_not_found(self):
        """Verify loading a missing model file raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            load_keras_model("models/definitely_missing_model.keras")

    def test_load_and_predict_cnn_and_dnn(self):
        """Verify saving, loading, and running predict_fashion_item() on CNN and DNN."""
        sample_bytes = _make_image_bytes("RGB", size=(40, 40))

        with tempfile.TemporaryDirectory() as tmpdir:
            cnn_path = os.path.join(tmpdir, "cnn_model.keras")
            dnn_path = os.path.join(tmpdir, "dnn_model.keras")

            cnn = build_cnn_model()
            dnn = build_dnn_model()
            cnn.save(cnn_path)
            dnn.save(dnn_path)

            loaded_cnn = load_keras_model(cnn_path)
            loaded_dnn = load_keras_model(dnn_path)

            for model, expected_type in ((loaded_cnn, "cnn"), (loaded_dnn, "dnn")):
                result = predict_fashion_item(model, sample_bytes, invert=False, top_k=3)
                self.assertEqual(result["model_type"], expected_type)
                self.assertIn(result["predicted_class_id"], range(10))
                self.assertEqual(
                    result["predicted_class"], LABEL_NAMES[result["predicted_class_id"]]
                )
                self.assertGreaterEqual(result["confidence"], 0.0)
                self.assertLessEqual(result["confidence"], 1.0)
                self.assertEqual(len(result["probabilities"]), 10)
                self.assertEqual(list(result["probabilities"].keys()), ORDERED_CLASS_NAMES)
                self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=4)
                self.assertEqual(len(result["top_k"]), 3)
                self.assertGreaterEqual(
                    result["top_k"][0]["confidence"], result["top_k"][1]["confidence"]
                )
                self.assertGreaterEqual(
                    result["top_k"][1]["confidence"], result["top_k"][2]["confidence"]
                )
                self.assertEqual(result["preprocessed_image"].shape, (28, 28))


if __name__ == "__main__":
    unittest.main()
