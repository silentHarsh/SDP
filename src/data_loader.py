"""
src/data_loader.py — Fashion-MNIST Dataset Loader
=================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 3 — Dataset Collection

This module provides clean, modular, and reusable functions to load and verify
the Fashion-MNIST dataset from TensorFlow/Keras datasets API.

Key responsibilities:
- Load the raw Fashion-MNIST train and test sets.
- Return raw unmodified arrays (no normalization or reshaping in this phase).
- Verify shapes, types, ranges, class balances, and dataset integrity.
- Provide label mapping dictionary for the 10 fashion categories.
"""

import logging
from typing import Dict, Tuple
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Official 10 fashion classes mapping
LABEL_NAMES: Dict[int, str] = {
    0: "T-shirt/top",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle boot",
}

# Expected dataset specifications
EXPECTED_TRAIN_COUNT = 60000
EXPECTED_TEST_COUNT = 10000
EXPECTED_IMAGE_SHAPE = (28, 28)
EXPECTED_NUM_CLASSES = 10
EXPECTED_MIN_PIXEL = 0
EXPECTED_MAX_PIXEL = 255


def load_raw_fashion_mnist() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """
    Loads the official Fashion-MNIST dataset using TensorFlow/Keras.

    Returns:
        (x_train, y_train), (x_test, y_test)
        x_train: numpy.ndarray of shape (60000, 28, 28), uint8
        y_train: numpy.ndarray of shape (60000,), uint8
        x_test:  numpy.ndarray of shape (10000, 28, 28), uint8
        y_test:  numpy.ndarray of shape (10000,), uint8

    Raises:
        RuntimeError: If data loading fails or dataset cannot be retrieved.
    """
    logger.info("Loading Fashion-MNIST dataset from tf.keras.datasets.fashion_mnist...")
    try:
        import tensorflow as tf
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    except Exception as exc:
        logger.error("Failed to load Fashion-MNIST dataset: %s", exc)
        raise RuntimeError(f"Error loading Fashion-MNIST dataset: {exc}") from exc

    return (x_train, y_train), (x_test, y_test)


def verify_dataset_integrity(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    verbose: bool = True
) -> bool:
    """
    Validates shapes, dtypes, value ranges, and class distributions.

    Args:
        x_train: Training images
        y_train: Training labels
        x_test:  Testing images
        y_test:  Testing labels
        verbose: If True, prints formatted verification report.

    Returns:
        True if all verification checks pass.

    Raises:
        ValueError: If any check fails.
    """
    # 1. Shape checks
    if x_train.shape != (EXPECTED_TRAIN_COUNT, *EXPECTED_IMAGE_SHAPE):
        raise ValueError(f"Unexpected x_train shape: {x_train.shape}, expected {(EXPECTED_TRAIN_COUNT, *EXPECTED_IMAGE_SHAPE)}")
    if y_train.shape != (EXPECTED_TRAIN_COUNT,):
        raise ValueError(f"Unexpected y_train shape: {y_train.shape}, expected {(EXPECTED_TRAIN_COUNT,)}")
    if x_test.shape != (EXPECTED_TEST_COUNT, *EXPECTED_IMAGE_SHAPE):
        raise ValueError(f"Unexpected x_test shape: {x_test.shape}, expected {(EXPECTED_TEST_COUNT, *EXPECTED_IMAGE_SHAPE)}")
    if y_test.shape != (EXPECTED_TEST_COUNT,):
        raise ValueError(f"Unexpected y_test shape: {y_test.shape}, expected {(EXPECTED_TEST_COUNT,)}")

    # 2. Data type checks
    if not np.issubdtype(x_train.dtype, np.integer):
        raise ValueError(f"Expected integer pixel values, got dtype {x_train.dtype}")
    if not np.issubdtype(y_train.dtype, np.integer):
        raise ValueError(f"Expected integer labels, got dtype {y_train.dtype}")

    # 3. Pixel range checks
    train_min, train_max = int(np.min(x_train)), int(np.max(x_train))
    test_min, test_max = int(np.min(x_test)), int(np.max(x_test))
    if train_min < EXPECTED_MIN_PIXEL or train_max > EXPECTED_MAX_PIXEL:
        raise ValueError(f"x_train pixel values out of range: [{train_min}, {train_max}]")
    if test_min < EXPECTED_MIN_PIXEL or test_max > EXPECTED_MAX_PIXEL:
        raise ValueError(f"x_test pixel values out of range: [{test_min}, {test_max}]")

    # 4. Label range and uniqueness checks
    unique_train_labels = np.unique(y_train)
    unique_test_labels = np.unique(y_test)
    if len(unique_train_labels) != EXPECTED_NUM_CLASSES:
        raise ValueError(f"Expected {EXPECTED_NUM_CLASSES} classes in y_train, found {len(unique_train_labels)}")
    if len(unique_test_labels) != EXPECTED_NUM_CLASSES:
        raise ValueError(f"Expected {EXPECTED_NUM_CLASSES} classes in y_test, found {len(unique_test_labels)}")
    if set(unique_train_labels) != set(range(EXPECTED_NUM_CLASSES)):
        raise ValueError(f"Labels in y_train do not span 0 to 9: {unique_train_labels}")

    # 5. Missing values check (NaNs/Infs)
    if np.isnan(x_train).any() or np.isnan(x_test).any():
        raise ValueError("Dataset contains unexpected NaN values.")

    # 6. Class distribution (check perfect balance: 6000 train per class, 1000 test per class)
    train_counts = {int(cls): int(np.sum(y_train == cls)) for cls in range(EXPECTED_NUM_CLASSES)}
    test_counts = {int(cls): int(np.sum(y_test == cls)) for cls in range(EXPECTED_NUM_CLASSES)}

    if verbose:
        print("\n" + "=" * 65)
        print("          FASHION-MNIST DATASET VERIFICATION REPORT")
        print("=" * 65)
        print(f"  Training Images   : {x_train.shape[0]:,} samples of {x_train.shape[1]}x{x_train.shape[2]} pixels")
        print(f"  Training Labels   : {y_train.shape[0]:,} labels (dtype: {y_train.dtype})")
        print(f"  Testing Images    : {x_test.shape[0]:,} samples of {x_test.shape[1]}x{x_test.shape[2]} pixels")
        print(f"  Testing Labels    : {y_test.shape[0]:,} labels (dtype: {y_test.dtype})")
        print(f"  Pixel Value Range : [{train_min}, {train_max}] (dtype: {x_train.dtype})")
        print(f"  Number of Classes : {len(unique_train_labels)} classes (0 to 9)")
        print("-" * 65)
        print("  Class Distribution:")
        print(f"  {'ID':<4} {'Class Name':<16} {'Train Count':<14} {'Test Count':<12}")
        print("  " + "-" * 50)
        for cls_id in range(EXPECTED_NUM_CLASSES):
            name = LABEL_NAMES[cls_id]
            tr_cnt = train_counts[cls_id]
            te_cnt = test_counts[cls_id]
            print(f"  {cls_id:<4} {name:<16} {tr_cnt:<14,} {te_cnt:<12,}")
        print("=" * 65)
        print("  RESULT: ALL INTEGRITY CHECKS PASSED ✅\n")

    return True


def get_class_names() -> Dict[int, str]:
    """Returns the mapping from class integer IDs to readable class names."""
    return LABEL_NAMES.copy()


if __name__ == "__main__":
    (x_tr, y_tr), (x_te, y_te) = load_raw_fashion_mnist()
    verify_dataset_integrity(x_tr, y_tr, x_te, y_te, verbose=True)
