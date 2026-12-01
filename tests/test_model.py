"""
tests/test_model.py — Unit Tests for DNN & CNN Model Architectures
==================================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 6 — Model Development

Tests:
1. DNN and CNN build and compile without errors.
2. Layer configurations match the documented system architecture.
3. Single-sample forward pass produces output shape (1, 10).
4. Batch forward pass produces output shape (batch_size, 10).
5. Softmax outputs lie in [0.0, 1.0] and sum to 1.0.
6. Validation errors are raised for invalid input shapes, classes, or learning rates.
"""

import unittest
import numpy as np
import tensorflow as tf

from src.model_dnn import build_dnn_model, verify_dnn_forward_pass
from src.model_cnn import build_cnn_model, verify_cnn_forward_pass


class TestModelArchitectures(unittest.TestCase):
    """Test suite verifying DNN and CNN model construction and forward passes."""

    @classmethod
    def setUpClass(cls):
        """Build DNN and CNN models once for structural and inference tests."""
        cls.dnn = build_dnn_model()
        cls.cnn = build_cnn_model()

    def test_dnn_builds_and_compiles(self):
        """Verify DNN compiles with Adam optimizer and sparse categorical loss."""
        self.assertIsInstance(self.dnn, tf.keras.Model)
        self.assertEqual(self.dnn.input_shape, (None, 784))
        self.assertEqual(self.dnn.output_shape, (None, 10))
        self.assertIsInstance(self.dnn.optimizer, tf.keras.optimizers.Adam)
        self.assertEqual(self.dnn.loss, "sparse_categorical_crossentropy")

    def test_dnn_layer_structure(self):
        """Verify DNN contains expected Dense and Dropout layers."""
        layer_types = [type(layer).__name__ for layer in self.dnn.layers]
        self.assertEqual(
            layer_types,
            ["Dense", "Dropout", "Dense", "Dropout", "Dense", "Dense"],
        )

    def test_dnn_forward_pass(self):
        """Verify DNN single and batch forward passes produce valid probabilities."""
        shape_1, sum_1 = verify_dnn_forward_pass(self.dnn, batch_size=1)
        self.assertEqual(shape_1, (1, 10))
        self.assertAlmostEqual(sum_1, 1.0, places=5)

        shape_8, sum_8 = verify_dnn_forward_pass(self.dnn, batch_size=8)
        self.assertEqual(shape_8, (8, 10))
        self.assertAlmostEqual(sum_8, 1.0, places=5)

    def test_cnn_builds_and_compiles(self):
        """Verify CNN compiles with Adam optimizer and sparse categorical loss."""
        self.assertIsInstance(self.cnn, tf.keras.Model)
        self.assertEqual(self.cnn.input_shape, (None, 28, 28, 1))
        self.assertEqual(self.cnn.output_shape, (None, 10))
        self.assertIsInstance(self.cnn.optimizer, tf.keras.optimizers.Adam)
        self.assertEqual(self.cnn.loss, "sparse_categorical_crossentropy")

    def test_cnn_layer_structure(self):
        """Verify CNN contains 2 Conv2D+MaxPool blocks, Flatten, Dense, Dropout, Dense."""
        layer_types = [type(layer).__name__ for layer in self.cnn.layers]
        self.assertEqual(
            layer_types,
            [
                "Conv2D",
                "MaxPooling2D",
                "Conv2D",
                "MaxPooling2D",
                "Flatten",
                "Dense",
                "Dropout",
                "Dense",
            ],
        )

    def test_cnn_forward_pass(self):
        """Verify CNN single and batch forward passes produce valid probabilities."""
        shape_1, sum_1 = verify_cnn_forward_pass(self.cnn, batch_size=1)
        self.assertEqual(shape_1, (1, 10))
        self.assertAlmostEqual(sum_1, 1.0, places=5)

        shape_8, sum_8 = verify_cnn_forward_pass(self.cnn, batch_size=8)
        self.assertEqual(shape_8, (8, 10))
        self.assertAlmostEqual(sum_8, 1.0, places=5)

    def test_softmax_probability_bounds(self):
        """Verify all predicted class probabilities are between 0.0 and 1.0."""
        dummy_dnn = np.random.default_rng(7).uniform(0.0, 1.0, size=(4, 784)).astype(np.float32)
        dummy_cnn = np.random.default_rng(7).uniform(0.0, 1.0, size=(4, 28, 28, 1)).astype(np.float32)

        preds_dnn = self.dnn(dummy_dnn, training=False).numpy()
        preds_cnn = self.cnn(dummy_cnn, training=False).numpy()

        self.assertTrue(np.all(preds_dnn >= 0.0) and np.all(preds_dnn <= 1.0))
        self.assertTrue(np.all(preds_cnn >= 0.0) and np.all(preds_cnn <= 1.0))

    def test_invalid_arguments_raise_value_error(self):
        """Verify bad hyperparameters raise informative ValueErrors."""
        with self.assertRaises(ValueError):
            build_dnn_model(input_shape=(28, 28))  # 2D not flattened
        with self.assertRaises(ValueError):
            build_cnn_model(input_shape=(784,))  # 1D missing spatial/channel dims
        with self.assertRaises(ValueError):
            build_dnn_model(num_classes=1)
        with self.assertRaises(ValueError):
            build_cnn_model(learning_rate=-0.01)


if __name__ == "__main__":
    unittest.main()
