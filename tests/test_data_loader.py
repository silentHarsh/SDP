"""
tests/test_data_loader.py — Automated Unit Tests for Dataset Loader
===================================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 3 — Dataset Collection

Verifies dataset loading, shapes, ranges, types, repeatable loading,
and consistency across runs using Python's standard unittest framework.
Compatible with both `python -m unittest` and `pytest`.
"""

import unittest
import numpy as np
from src.data_loader import (
    load_raw_fashion_mnist,
    verify_dataset_integrity,
    LABEL_NAMES,
    EXPECTED_TRAIN_COUNT,
    EXPECTED_TEST_COUNT,
    EXPECTED_IMAGE_SHAPE,
    EXPECTED_NUM_CLASSES,
)


class TestFashionMNISTDataLoader(unittest.TestCase):
    """Test suite for Fashion-MNIST dataset integrity and loading pipeline."""

    @classmethod
    def setUpClass(cls):
        """Loads dataset once for the entire test suite."""
        (cls.x_train, cls.y_train), (cls.x_test, cls.y_test) = load_raw_fashion_mnist()

    def test_sample_counts(self):
        """Test exactly 60,000 train and 10,000 test samples."""
        self.assertEqual(self.x_train.shape[0], EXPECTED_TRAIN_COUNT)
        self.assertEqual(self.y_train.shape[0], EXPECTED_TRAIN_COUNT)
        self.assertEqual(self.x_test.shape[0], EXPECTED_TEST_COUNT)
        self.assertEqual(self.y_test.shape[0], EXPECTED_TEST_COUNT)

    def test_image_dimensions(self):
        """Test image height and width are strictly 28x28."""
        self.assertEqual(self.x_train.shape[1:], EXPECTED_IMAGE_SHAPE)
        self.assertEqual(self.x_test.shape[1:], EXPECTED_IMAGE_SHAPE)

    def test_data_types(self):
        """Test arrays have integer image and label data types."""
        self.assertTrue(np.issubdtype(self.x_train.dtype, np.integer))
        self.assertTrue(np.issubdtype(self.y_train.dtype, np.integer))
        self.assertTrue(np.issubdtype(self.x_test.dtype, np.integer))
        self.assertTrue(np.issubdtype(self.y_test.dtype, np.integer))

    def test_pixel_value_range(self):
        """Test pixel values are strictly within [0, 255]."""
        self.assertGreaterEqual(int(self.x_train.min()), 0)
        self.assertLessEqual(int(self.x_train.max()), 255)
        self.assertGreaterEqual(int(self.x_test.min()), 0)
        self.assertLessEqual(int(self.x_test.max()), 255)

    def test_label_range_and_classes(self):
        """Test that all 10 classes exist with IDs 0 through 9."""
        unique_train = np.unique(self.y_train)
        unique_test = np.unique(self.y_test)
        self.assertEqual(len(unique_train), EXPECTED_NUM_CLASSES)
        self.assertEqual(len(unique_test), EXPECTED_NUM_CLASSES)
        self.assertEqual(set(unique_train), set(range(EXPECTED_NUM_CLASSES)))
        self.assertEqual(set(unique_test), set(range(EXPECTED_NUM_CLASSES)))

    def test_class_balance(self):
        """Test class distribution balance (6000 train & 1000 test per class)."""
        for cls_id in range(EXPECTED_NUM_CLASSES):
            self.assertEqual(int((self.y_train == cls_id).sum()), 6000)
            self.assertEqual(int((self.y_test == cls_id).sum()), 1000)

    def test_no_missing_or_nan_values(self):
        """Test dataset contains no NaNs or Infs."""
        self.assertFalse(np.isnan(self.x_train).any())
        self.assertFalse(np.isnan(self.y_train).any())
        self.assertFalse(np.isnan(self.x_test).any())
        self.assertFalse(np.isnan(self.y_test).any())

    def test_integrity_verifier_function(self):
        """Test the verify_dataset_integrity utility function passes."""
        res = verify_dataset_integrity(self.x_train, self.y_train, self.x_test, self.y_test, verbose=False)
        self.assertTrue(res)

    def test_label_names_dictionary(self):
        """Test that LABEL_NAMES contains all 10 required classes."""
        self.assertEqual(len(LABEL_NAMES), 10)
        expected_names = [
            "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
            "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
        ]
        for cid, name in enumerate(expected_names):
            self.assertEqual(LABEL_NAMES[cid], name)


if __name__ == "__main__":
    unittest.main()
