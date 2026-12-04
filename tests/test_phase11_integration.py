"""
tests/test_phase11_integration.py — Phase 11 End-to-End Integration & System Tests
==================================================================================
Tests:
- Genuine `models/checkpoints/cnn_optimized_best.keras` loading and inference
- Multi-category Fashion-MNIST ground-truth prediction verification
- Valid PNG, JPG/JPEG, grayscale, RGB, RGBA, unexpected dimensions, and large images
- Unsupported file format, corrupted bytes, empty upload, and missing model handling
- Path sanitization in user-facing error messages
- Model caching verification and latency measurements
"""

import io
import os
import sys
import time
import unittest
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.utils import (
    LABEL_NAMES,
    ORDERED_CLASS_NAMES,
    discover_available_models,
    load_cached_model,
    load_keras_model,
    predict_fashion_item,
    preprocess_image,
)

EXPECTED_FASHION_MNIST_LABELS = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def _encode_pil(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class TestPhase11Integration(unittest.TestCase):
    """Comprehensive Phase 11 integration, validation, and reliability tests."""

    @classmethod
    def setUpClass(cls):
        cls.discovered = discover_available_models()
        cls.opt_info = cls.discovered.get("cnn_optimized")
        if cls.opt_info is None:
            raise unittest.SkipTest("Optimized checkpoint cnn_optimized_best.keras not found.")

        t0 = time.perf_counter()
        cls.opt_model = load_keras_model(cls.opt_info["path"])
        cls.model_load_ms = (time.perf_counter() - t0) * 1000.0

    def test_genuine_optimized_checkpoint_discovery_and_schema(self):
        """Verify cnn_optimized_best.keras is discovered first with valid shapes and labels."""
        self.assertEqual(list(self.discovered.keys())[0], "cnn_optimized")
        self.assertEqual(self.opt_info["filename"], "cnn_optimized_best.keras")
        self.assertEqual(tuple(self.opt_model.input_shape[1:]), (28, 28, 1))
        self.assertEqual(tuple(self.opt_model.output_shape[1:]), (10,))
        self.assertEqual(ORDERED_CLASS_NAMES, EXPECTED_FASHION_MNIST_LABELS)

    def test_genuine_multi_category_fashion_mnist_predictions(self):
        """Run genuine inference on real Fashion-MNIST images across multiple categories."""
        npz_path = os.path.join("data", "processed", "fashion_mnist_processed.npz")
        if not os.path.exists(npz_path):
            self.skipTest("Processed dataset archive not present locally.")

        with np.load(npz_path) as archive:
            x_val = archive["x_val_cnn"]
            y_val = archive["y_val"]

        correct = 0
        latencies_ms = []
        for class_id in range(10):
            idx = int(np.where(y_val == class_id)[0][0])
            uint8_img = np.clip(x_val[idx, :, :, 0] * 255.0, 0, 255).astype(np.uint8)
            png_bytes = _encode_pil(Image.fromarray(uint8_img, mode="L"), fmt="PNG")

            result = predict_fashion_item(self.opt_model, png_bytes, invert=False, top_k=3)
            latencies_ms.append(result["inference_ms"])
            self.assertEqual(len(result["top_k"]), 3)
            self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=4)
            self.assertGreaterEqual(result["top_k"][0]["confidence"], result["top_k"][1]["confidence"])
            self.assertGreaterEqual(result["top_k"][1]["confidence"], result["top_k"][2]["confidence"])
            if result["predicted_class_id"] == class_id:
                correct += 1

        # With a >92% validation CNN, at least 7/10 representative validation samples should match
        self.assertGreaterEqual(correct, 7, f"Only {correct}/10 validation samples matched ground truth.")
        self.assertLess(float(np.mean(latencies_ms)), 500.0)

    def test_valid_png_jpeg_and_color_modes(self):
        """Verify PNG, JPG/JPEG, grayscale, RGB, RGBA, unexpected dims, and large images."""
        cases = [
            ("PNG", Image.new("L", (28, 28), color=180)),
            ("JPEG", Image.new("RGB", (120, 90), color=(210, 120, 60))),
            ("PNG", Image.new("RGBA", (64, 64), color=(100, 150, 200, 128))),
            ("PNG", Image.new("RGB", (1, 200), color=(50, 50, 50))),
            ("JPEG", Image.new("RGB", (2048, 2048), color=(30, 30, 30))),
        ]
        for fmt, pil_img in cases:
            raw = _encode_pil(pil_img, fmt=fmt)
            t0 = time.perf_counter()
            model_in, preview, _ = preprocess_image(raw, model_type="cnn")
            prep_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(model_in.shape, (1, 28, 28, 1))
            self.assertEqual(model_in.dtype, np.float32)
            self.assertEqual(preview.shape, (28, 28))
            self.assertGreaterEqual(float(model_in.min()), 0.0)
            self.assertLessEqual(float(model_in.max()), 1.0)
            self.assertLess(prep_ms, 2000.0)

            res = predict_fashion_item(self.opt_model, raw, top_k=3)
            self.assertIn(res["predicted_class_id"], range(10))
            self.assertEqual(res["predicted_class"], LABEL_NAMES[res["predicted_class_id"]])

    def test_invalid_inputs_and_error_sanitization(self):
        """Verify unsupported formats, corrupted data, empty upload, and no path leakage."""
        invalid_payloads = [
            None,
            b"",
            b"plain text file pretending to be an image",
            b"%PDF-1.4\n%fake pdf payload",
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRcorrupted",
        ]
        for payload in invalid_payloads:
            with self.assertRaises(ValueError):
                preprocess_image(payload, model_type="cnn")

        secret_dir = os.path.join("C:", "secret_dir", "private_sub")
        missing_img_path = os.path.join(secret_dir, "missing_image.png")
        with self.assertRaises(ValueError) as ctx_img:
            preprocess_image(missing_img_path, model_type="cnn")
        self.assertNotIn("secret_dir", str(ctx_img.exception))

        missing_model_path = os.path.join("models", "checkpoints", "does_not_exist_123.keras")
        with self.assertRaises(FileNotFoundError) as ctx_mod:
            load_keras_model(missing_model_path)
        self.assertNotIn("checkpoints", str(ctx_mod.exception))

    def test_prediction_failure_handling_with_invalid_mock_model(self):
        """Verify non-finite or malformed model outputs raise ValueError cleanly."""
        bad_model = MagicMock()
        bad_model.input_shape = (None, 28, 28, 1)
        bad_output = MagicMock()
        bad_output.numpy.return_value = np.full((1, 10), np.nan, dtype=np.float32)
        bad_model.return_value = bad_output

        valid_png = _encode_pil(Image.new("L", (28, 28), color=128), fmt="PNG")
        with self.assertRaises(ValueError):
            predict_fashion_item(bad_model, valid_png)

    def test_cached_model_loader_preserves_single_instance(self):
        """Verify Streamlit @st.cache_resource returns the same cached model object."""
        m1 = load_cached_model(self.opt_info["path"])
        m2 = load_cached_model(self.opt_info["path"])
        self.assertIs(m1, m2)


if __name__ == "__main__":
    unittest.main()
