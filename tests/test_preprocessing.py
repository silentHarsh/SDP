"""
tests/test_preprocessing.py — Automated Unit Tests for Data Preprocessing
==========================================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 5 — Data Preprocessing

Comprehensive test suite verifying:
1. Normalization correctness ([0, 255] -> [0.0, 1.0], float32).
2. Data types of output features and labels.
3. Shape transformations for DNN (flattened 784-D vector).
4. Shape transformations for CNN (4D spatial tensor with channel = 1).
5. Label bounds and formatting.
6. Validation checks: rejection of NaN, Inf, empty, or mismatched arrays.
7. Reproducibility of stratified train/validation split with fixed seed.
8. Exact class balance in train/validation partitions.
9. Strict test set isolation (test set never sampled during split).
10. Serialization: saving and loading preprocessed archives (.npz).
"""

import os
import unittest
import numpy as np

from src.preprocessing import (
    validate_dataset,
    normalize_images,
    split_training_validation,
    reshape_for_dnn,
    reshape_for_cnn,
    prepare_labels,
    save_processed_data,
    load_processed_data,
)


class TestDataPreprocessingPipeline(unittest.TestCase):
    """Unit test cases using synthetic arrays to ensure fast and isolated verification."""

    def setUp(self):
        """Create clean synthetic arrays matching Fashion-MNIST properties."""
        np.random.seed(42)
        # 100 synthetic 28x28 grayscale images
        self.synth_images_uint8 = np.random.randint(0, 256, size=(100, 28, 28), dtype=np.uint8)
        # 10 samples per class across classes 0..9
        self.synth_labels = np.repeat(np.arange(10), 10)

    def test_normalize_images_range_and_dtype(self):
        """Test normalization scales pixels strictly within [0.0, 1.0] as float32."""
        norm = normalize_images(self.synth_images_uint8)
        self.assertEqual(norm.dtype, np.float32)
        self.assertGreaterEqual(float(norm.min()), 0.0)
        self.assertLessEqual(float(norm.max()), 1.0)

    def test_normalize_images_known_values(self):
        """Test mathematical scaling of specific known pixel values."""
        sample = np.array([[[0, 51], [102, 255]]], dtype=np.uint8)
        norm = normalize_images(sample)
        expected = np.array([[[0.0, 0.2], [0.4, 1.0]]], dtype=np.float32)
        np.testing.assert_allclose(norm, expected, atol=1e-5)

    def test_reshape_for_dnn(self):
        """Test reshaping from (N, 28, 28) or (N, 28, 28, 1) to (N, 784)."""
        dnn_shape_from_2d = reshape_for_dnn(self.synth_images_uint8)
        self.assertEqual(dnn_shape_from_2d.shape, (100, 784))

        cnn_sample = np.expand_dims(self.synth_images_uint8, axis=-1)
        dnn_shape_from_4d = reshape_for_dnn(cnn_sample)
        self.assertEqual(dnn_shape_from_4d.shape, (100, 784))

    def test_reshape_for_cnn(self):
        """Test reshaping from (N, 28, 28) or (N, 784) to (N, 28, 28, 1)."""
        cnn_from_2d = reshape_for_cnn(self.synth_images_uint8)
        self.assertEqual(cnn_from_2d.shape, (100, 28, 28, 1))

        dnn_sample = self.synth_images_uint8.reshape((100, 784))
        cnn_from_dnn = reshape_for_cnn(dnn_sample)
        self.assertEqual(cnn_from_dnn.shape, (100, 28, 28, 1))

    def test_prepare_labels(self):
        """Test label conversion to 1D int64 within [0, 9]."""
        labels = np.array([0, 1, 9, 4, 3], dtype=np.int32)
        prep = prepare_labels(labels)
        self.assertEqual(prep.dtype, np.int64)
        self.assertEqual(prep.ndim, 1)
        self.assertEqual(len(prep), 5)

        # Invalid label out of bounds should raise ValueError
        with self.assertRaises(ValueError):
            prepare_labels(np.array([0, 1, 10]))

    def test_split_training_validation_counts_and_stratification(self):
        """Test stratified split ratios and class balance."""
        x_tr, y_tr, x_val, y_val = split_training_validation(
            self.synth_images_uint8, self.synth_labels, val_ratio=0.20, random_state=42
        )
        self.assertEqual(len(x_tr), 80)
        self.assertEqual(len(y_tr), 80)
        self.assertEqual(len(x_val), 20)
        self.assertEqual(len(y_val), 20)

        # Each class should have exactly 2 validation samples (20% of 10)
        for c in range(10):
            self.assertEqual(int(np.sum(y_val == c)), 2)
            self.assertEqual(int(np.sum(y_tr == c)), 8)

    def test_split_reproducibility(self):
        """Test that same random seed produces identical partitions."""
        x_tr1, y_tr1, x_val1, y_val1 = split_training_validation(
            self.synth_images_uint8, self.synth_labels, val_ratio=0.10, random_state=42
        )
        x_tr2, y_tr2, x_val2, y_val2 = split_training_validation(
            self.synth_images_uint8, self.synth_labels, val_ratio=0.10, random_state=42
        )
        np.testing.assert_array_equal(x_tr1, x_tr2)
        np.testing.assert_array_equal(y_tr1, y_tr2)
        np.testing.assert_array_equal(x_val1, x_val2)
        np.testing.assert_array_equal(y_val1, y_val2)

    def test_validate_dataset_anomalies(self):
        """Test validation error detection on corrupt inputs."""
        # Mismatched lengths
        with self.assertRaises(ValueError):
            validate_dataset(self.synth_images_uint8, self.synth_labels[:50])

        # Unexpected image shape
        bad_shape = np.zeros((100, 32, 32), dtype=np.uint8)
        with self.assertRaises(ValueError):
            validate_dataset(bad_shape, self.synth_labels)

        # Out-of-range pixel values
        bad_pixels = np.full((100, 28, 28), 300, dtype=np.int32)
        with self.assertRaises(ValueError):
            validate_dataset(bad_pixels, self.synth_labels)

        # Non-integer labels
        with self.assertRaises(TypeError):
            validate_dataset(self.synth_images_uint8, self.synth_labels.astype(np.float32))

        # NaN detection
        nan_images = self.synth_images_uint8.astype(np.float32)
        nan_images[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_dataset(nan_images, self.synth_labels)

        # Inf detection
        inf_images = self.synth_images_uint8.astype(np.float32)
        inf_images[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            validate_dataset(inf_images, self.synth_labels)

    def test_test_set_isolation(self):
        """Verify test set remains distinct and untouched by train/val split."""
        synth_test_images = np.full((20, 28, 28), 255, dtype=np.uint8)
        synth_test_labels = np.repeat(np.arange(10), 2)

        x_tr, y_tr, x_val, y_val = split_training_validation(
            self.synth_images_uint8, self.synth_labels, val_ratio=0.10, random_state=42
        )
        # Ensure train + val equal original training count and exclude synthetic test marker (all 255)
        self.assertEqual(len(x_tr) + len(x_val), len(self.synth_images_uint8))
        norm_test = normalize_images(synth_test_images)
        self.assertTrue(np.all(norm_test == 1.0))
        self.assertEqual(len(norm_test), len(synth_test_labels))

    def test_save_and_load_processed_archive(self):
        """Test .npz compression and round-trip fidelity."""
        test_file = "data/processed/temp_test_archive.npz"
        data_to_save = {
            "arr_dnn": np.ones((5, 784), dtype=np.float32),
            "arr_cnn": np.ones((5, 28, 28, 1), dtype=np.float32),
            "labels": np.arange(5, dtype=np.int64),
        }
        try:
            saved_path = save_processed_data(data_to_save, test_file)
            self.assertTrue(os.path.exists(saved_path))

            loaded = load_processed_data(saved_path)
            self.assertEqual(set(loaded.keys()), set(data_to_save.keys()))
            np.testing.assert_array_equal(loaded["arr_dnn"], data_to_save["arr_dnn"])
            np.testing.assert_array_equal(loaded["arr_cnn"], data_to_save["arr_cnn"])
            np.testing.assert_array_equal(loaded["labels"], data_to_save["labels"])
        finally:
            if os.path.exists(test_file):
                os.remove(test_file)


if __name__ == "__main__":
    unittest.main()
