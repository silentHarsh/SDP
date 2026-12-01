"""
src/preprocessing.py — Fashion-MNIST Data Preprocessing Pipeline
================================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 5 — Data Preprocessing

This module provides clean, modular, and reusable functions to prepare raw
Fashion-MNIST data for deep learning model training (DNN and CNN).

Pipeline Stages:
1. Validation: verify shape, dtype, ranges, and absence of NaNs/Infs.
2. Normalization: scale pixel values from [0, 255] to [0.0, 1.0] using float32.
3. Train/Val Split: stratified, reproducible 90/10 split of the 60,000 training
   samples (54,000 train / 6,000 validation). Test set (10,000) is kept 100% isolated.
4. Reshaping:
   - DNN input: (batch, 784)
   - CNN input: (batch, 28, 28, 1)
5. Label formatting: sparse integer categorical labels (0 to 9, int64/int32).
6. Persistence: save and load preprocessed arrays to/from compressed .npz archives.
"""

import os
import sys
import logging
from typing import Dict, Tuple, Optional
import numpy as np

# Ensure project root is in sys.path for direct module execution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Constants
EXPECTED_RAW_IMAGE_SHAPE = (28, 28)
EXPECTED_NUM_CLASSES = 10
RANDOM_STATE_DEFAULT = 42
TRAIN_VAL_SPLIT_RATIO = 0.10  # 10% of 60,000 = 6,000 validation samples


def validate_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    expected_count: Optional[int] = None,
    dataset_name: str = "Dataset",
    is_normalized: Optional[bool] = None
) -> bool:
    """
    Validates dataset integrity before or after transformation.

    Checks:
    - Images and labels are non-empty numpy ndarrays.
    - Matching sample count between images and labels.
    - Image dimensions match (N, 28, 28), (N, 784), or (N, 28, 28, 1); labels are 1D.
    - Correct numeric data types (integer or float for images; integer for labels).
    - Labels contain integer values within [0, 9].
    - Pixel values lie within valid ranges ([0, 255] raw or [0.0, 1.0] normalized).
    - No NaN or Inf values exist in either array.

    Args:
        images: Image array (raw or preprocessed).
        labels: 1D label array.
        expected_count: Optional integer specifying expected number of samples.
        dataset_name: Name used in error/log messages.
        is_normalized: If True, enforces float32 and [0.0, 1.0] range. If False, enforces [0, 255].

    Returns:
        True if all validation checks succeed.

    Raises:
        TypeError: If inputs are not numpy arrays or have invalid dtypes.
        ValueError: If any validation rule is violated.
    """
    if not isinstance(images, np.ndarray) or not isinstance(labels, np.ndarray):
        raise TypeError(f"[{dataset_name}] Both images and labels must be numpy.ndarray.")

    if images.size == 0 or labels.size == 0:
        raise ValueError(f"[{dataset_name}] Images and labels cannot be empty.")

    if not (np.issubdtype(images.dtype, np.integer) or np.issubdtype(images.dtype, np.floating)):
        raise TypeError(f"[{dataset_name}] Images must have numeric dtype, got {images.dtype}.")

    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError(f"[{dataset_name}] Labels must have integer dtype, got {labels.dtype}.")

    if labels.ndim != 1:
        raise ValueError(f"[{dataset_name}] Labels must be 1D, got shape {labels.shape}.")

    valid_shapes = ((28, 28), (784,), (28, 28, 1))
    if images.ndim < 2 or images.shape[1:] not in valid_shapes:
        raise ValueError(
            f"[{dataset_name}] Unexpected image shape {images.shape}. "
            f"Sample shape must be one of {valid_shapes}."
        )

    if len(images) != len(labels):
        raise ValueError(
            f"[{dataset_name}] Mismatched counts: {len(images)} images vs {len(labels)} labels."
        )

    if expected_count is not None and len(images) != expected_count:
        raise ValueError(
            f"[{dataset_name}] Expected {expected_count} samples, but found {len(images)}."
        )

    # Check for NaN / Inf
    if np.isnan(images).any() or np.isinf(images).any():
        raise ValueError(f"[{dataset_name}] Images contain NaN or Inf values.")
    if np.isnan(labels).any() or np.isinf(labels).any():
        raise ValueError(f"[{dataset_name}] Labels contain NaN or Inf values.")

    # Check pixel value ranges
    min_px, max_px = float(images.min()), float(images.max())
    if is_normalized is True:
        if images.dtype != np.float32:
            raise TypeError(f"[{dataset_name}] Normalized images must be float32, got {images.dtype}.")
        if min_px < 0.0 or max_px > 1.0:
            raise ValueError(f"[{dataset_name}] Normalized pixel range [{min_px}, {max_px}] exceeds [0.0, 1.0].")
    else:
        if min_px < 0.0 or max_px > 255.0:
            raise ValueError(f"[{dataset_name}] Pixel range [{min_px}, {max_px}] outside valid bounds [0, 255].")

    # Check label range
    unique_labels = np.unique(labels)
    if not np.all(np.isin(unique_labels, list(range(EXPECTED_NUM_CLASSES)))):
        raise ValueError(f"[{dataset_name}] Labels contain invalid classes: {unique_labels}")

    logger.info(
        "[%s] Validation PASSED: %d samples, image shape=%s (dtype=%s), label shape=%s",
        dataset_name, len(images), images.shape, images.dtype, labels.shape
    )
    return True


def normalize_images(images: np.ndarray) -> np.ndarray:
    """
    Scales image pixel values from integer range [0, 255] to float32 range [0.0, 1.0].

    Formula:
        normalized_image = image / 255.0

    Why float32?
    - Deep learning frameworks (TensorFlow/Keras) are optimized for single-precision 32-bit floats.
    - float64 doubles RAM usage unnecessarily with zero accuracy gain for 8-bit images.
    - Normalization maps the dark background to 0.0 and foreground fabrics to (0.0, 1.0],
      preventing exploding gradients and ensuring numerical stability during backpropagation.

    Args:
        images: Numpy array of images (dtype uint8 or float, range [0, 255]).

    Returns:
        Numpy array of normalized images with dtype np.float32 and range [0.0, 1.0].
    """
    if not isinstance(images, np.ndarray):
        raise TypeError("Images must be a numpy.ndarray.")

    if images.size == 0:
        raise ValueError("Cannot normalize an empty array.")

    # Convert to float32 and scale
    normalized = images.astype(np.float32) / 255.0

    # Ensure range bounds strictly hold
    min_val, max_val = float(normalized.min()), float(normalized.max())
    if min_val < 0.0 or max_val > 1.0:
        raise ValueError(f"Normalization failed: pixel values [{min_val}, {max_val}] out of [0.0, 1.0].")

    return normalized


def split_training_validation(
    images: np.ndarray,
    labels: np.ndarray,
    val_ratio: float = TRAIN_VAL_SPLIT_RATIO,
    random_state: int = RANDOM_STATE_DEFAULT
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Splits training data into training and validation sets using stratified sampling.

    Reproducibility & Stratification:
    - Fixed random_state ensures identical splits across runs.
    - Stratified splitting guarantees that each of the 10 classes has an identical
      proportion in both the train and validation sets (e.g. 5,400 train, 600 val per class).

    IMPORTANT:
    The 10,000 test images are NEVER passed into this function. The test set
    remains completely isolated for the final evaluation phase.

    Args:
        images: Full training image array (e.g. 60,000 samples).
        labels: Full training label array (e.g. 60,000 labels).
        val_ratio: Fraction of samples to allocate to validation (default: 0.10).
        random_state: Seed for the random number generator (default: 42).

    Returns:
        (x_train, y_train, x_val, y_val)
    """
    if len(images) != len(labels):
        raise ValueError("Images and labels must have the same length.")

    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be between 0 and 1, got {val_ratio}.")

    rng = np.random.RandomState(random_state)
    train_indices = []
    val_indices = []

    # Perform stratified split per class
    unique_classes = np.unique(labels)
    for c in unique_classes:
        c_idx = np.where(labels == c)[0]
        rng.shuffle(c_idx)
        n_val = int(round(len(c_idx) * val_ratio))
        val_indices.extend(c_idx[:n_val])
        train_indices.extend(c_idx[n_val:])

    train_indices = np.array(train_indices)
    val_indices = np.array(val_indices)

    # Shuffle combined indices deterministically
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    x_train, y_train = images[train_indices], labels[train_indices]
    x_val, y_val = images[val_indices], labels[val_indices]

    logger.info(
        "Stratified split complete: %d train samples, %d val samples (ratio=%.2f, seed=%d)",
        len(x_train), len(x_val), val_ratio, random_state
    )
    return x_train, y_train, x_val, y_val


def reshape_for_dnn(images: np.ndarray) -> np.ndarray:
    """
    Flattens 2D images (or 3D tensors) into 1D vectors for Dense Neural Networks.

    Shape transformation:
        (N, 28, 28) -> (N, 784)
        (N, 28, 28, 1) -> (N, 784)

    Why 784?
        28 pixels * 28 pixels = 784 numerical inputs for fully-connected layers.

    Args:
        images: Array of shape (N, 28, 28) or (N, 28, 28, 1).

    Returns:
        Reshaped array of shape (N, 784).
    """
    if images.ndim == 2 and images.shape[1] == 784:
        return images  # already reshaped

    n_samples = images.shape[0]
    total_pixels = np.prod(images.shape[1:])
    if total_pixels != 784:
        raise ValueError(f"Expected 784 total pixels per image, got {total_pixels} (shape={images.shape}).")

    return images.reshape((n_samples, 784))


def reshape_for_cnn(images: np.ndarray) -> np.ndarray:
    """
    Adds an explicit single grayscale channel dimension for Convolutional Neural Networks.

    Shape transformation:
        (N, 28, 28) -> (N, 28, 28, 1)

    Why (28, 28, 1)?
        TensorFlow 2D convolutions (Conv2D) expect a 4D tensor:
        (batch_size, height, width, channels).
        Grayscale images have channels = 1.

    Args:
        images: Array of shape (N, 28, 28) or already (N, 28, 28, 1).

    Returns:
        Reshaped array of shape (N, 28, 28, 1).
    """
    if images.ndim == 4 and images.shape[1:] == (28, 28, 1):
        return images  # already in CNN format

    if images.ndim == 3 and images.shape[1:] == (28, 28):
        return np.expand_dims(images, axis=-1)

    if images.ndim == 2 and images.shape[1] == 784:
        # If passed flattened array, restore 28x28x1
        return images.reshape((-1, 28, 28, 1))

    raise ValueError(f"Cannot reshape array with shape {images.shape} to (N, 28, 28, 1).")


def prepare_labels(labels: np.ndarray) -> np.ndarray:
    """
    Ensures labels are formatted as 1D arrays of integer type (int64) in [0, 9].

    Why sparse integer categorical labels?
    - Uses sparse_categorical_crossentropy loss in Keras.
    - Saves memory compared to one-hot encoding (1 integer vs 10 floats per sample).
    - Simpler to index, compare, and display.

    Args:
        labels: Input label array.

    Returns:
        1D numpy array of dtype np.int64.
    """
    labels_int = labels.astype(np.int64).flatten()
    if np.any(labels_int < 0) or np.any(labels_int >= EXPECTED_NUM_CLASSES):
        raise ValueError(f"Labels must be in range [0, 9], found min={labels_int.min()}, max={labels_int.max()}.")
    return labels_int


def save_processed_data(
    data_dict: Dict[str, np.ndarray],
    output_path: str
) -> str:
    """
    Saves a dictionary of preprocessed arrays to a compressed .npz archive.

    Args:
        data_dict: Dictionary mapping array names to numpy arrays.
        output_path: Target file path (e.g. data/processed/fashion_mnist_processed.npz).

    Returns:
        The absolute path to the saved archive.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.savez_compressed(output_path, **data_dict)
    logger.info("Saved compressed processed dataset to: %s (%d arrays)", output_path, len(data_dict))
    return os.path.abspath(output_path)


def load_processed_data(file_path: str) -> Dict[str, np.ndarray]:
    """
    Loads preprocessed arrays from a compressed .npz archive.

    Args:
        file_path: Path to the .npz archive.

    Returns:
        Dictionary mapping array names to numpy arrays.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Processed dataset archive not found: {file_path}")

    with np.load(file_path) as loaded:
        data = {key: loaded[key] for key in loaded.files}

    logger.info("Loaded processed dataset from: %s (%d arrays)", file_path, len(data))
    return data


def run_full_preprocessing_pipeline(
    random_state: int = RANDOM_STATE_DEFAULT,
    save_output: bool = True,
    output_dir: str = "data/processed"
) -> Dict[str, np.ndarray]:
    """
    Executes the complete end-to-end preprocessing pipeline:
    1. Loads raw dataset using src.data_loader.
    2. Validates raw data integrity.
    3. Normalizes images to [0.0, 1.0] float32.
    4. Performs stratified 90/10 split on training data (54,000 train / 6,000 val).
    5. Keeps test set (10,000) completely isolated.
    6. Formats inputs for both DNN (784) and CNN (28, 28, 1).
    7. Formats sparse labels.
    8. Optionally saves all arrays to data/processed/fashion_mnist_processed.npz.

    Returns:
        Dictionary containing all preprocessed splits:
        - x_train_dnn, x_val_dnn, x_test_dnn
        - x_train_cnn, x_val_cnn, x_test_cnn
        - y_train, y_val, y_test
    """
    from src.data_loader import load_raw_fashion_mnist

    logger.info("Starting complete Phase 5 preprocessing pipeline...")

    # Step 1: Load raw data
    (raw_x_train, raw_y_train), (raw_x_test, raw_y_test) = load_raw_fashion_mnist()

    # Step 2: Validate raw inputs
    validate_dataset(raw_x_train, raw_y_train, expected_count=60000, dataset_name="Raw Training", is_normalized=False)
    validate_dataset(raw_x_test, raw_y_test, expected_count=10000, dataset_name="Raw Testing", is_normalized=False)

    # Step 3: Normalize images
    norm_x_train = normalize_images(raw_x_train)
    norm_x_test = normalize_images(raw_x_test)

    # Step 4: Stratified Train / Validation Split (54,000 / 6,000)
    x_train_2d, y_train, x_val_2d, y_val = split_training_validation(
        norm_x_train, raw_y_train, val_ratio=TRAIN_VAL_SPLIT_RATIO, random_state=random_state
    )
    y_test = raw_y_test

    # Step 5: Format labels
    y_train = prepare_labels(y_train)
    y_val = prepare_labels(y_val)
    y_test = prepare_labels(y_test)

    # Step 6: Reshape for DNN (784 features)
    x_train_dnn = reshape_for_dnn(x_train_2d)
    x_val_dnn = reshape_for_dnn(x_val_2d)
    x_test_dnn = reshape_for_dnn(norm_x_test)

    # Step 7: Reshape for CNN (28x28x1 features)
    x_train_cnn = reshape_for_cnn(x_train_2d)
    x_val_cnn = reshape_for_cnn(x_val_2d)
    x_test_cnn = reshape_for_cnn(norm_x_test)

    # Step 8: Validate all final splits
    validate_dataset(x_train_dnn, y_train, expected_count=54000, dataset_name="Processed Train DNN", is_normalized=True)
    validate_dataset(x_val_dnn, y_val, expected_count=6000, dataset_name="Processed Val DNN", is_normalized=True)
    validate_dataset(x_test_dnn, y_test, expected_count=10000, dataset_name="Processed Test DNN", is_normalized=True)
    validate_dataset(x_train_cnn, y_train, expected_count=54000, dataset_name="Processed Train CNN", is_normalized=True)
    validate_dataset(x_val_cnn, y_val, expected_count=6000, dataset_name="Processed Val CNN", is_normalized=True)
    validate_dataset(x_test_cnn, y_test, expected_count=10000, dataset_name="Processed Test CNN", is_normalized=True)

    processed_data = {
        "x_train_dnn": x_train_dnn,
        "x_val_dnn": x_val_dnn,
        "x_test_dnn": x_test_dnn,
        "x_train_cnn": x_train_cnn,
        "x_val_cnn": x_val_cnn,
        "x_test_cnn": x_test_cnn,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }

    # Step 9: Save if requested
    if save_output:
        archive_path = os.path.join(output_dir, "fashion_mnist_processed.npz")
        save_processed_data(processed_data, archive_path)

    logger.info("Phase 5 Preprocessing Pipeline Completed Successfully! ✅")
    return processed_data


if __name__ == "__main__":
    run_full_preprocessing_pipeline()
