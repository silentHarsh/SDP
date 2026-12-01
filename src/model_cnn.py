"""
src/model_cnn.py — Convolutional Neural Network (CNN) Architecture
==================================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 6 — Model Development

This module defines and compiles the Convolutional Neural Network (CNN)
architecture for classifying Fashion-MNIST images (10 classes).

Architecture (per docs/SYSTEM_ARCHITECTURE.md):
    Input (28, 28, 1) -> Conv2D(32, 3x3, ReLU) -> MaxPooling2D(2x2)
                      -> Conv2D(64, 3x3, ReLU) -> MaxPooling2D(2x2)
                      -> Flatten()
                      -> Dense(128, ReLU) -> Dropout(0.3)
                      -> Dense(10, Softmax)

Note: This phase focuses on architecture design, compilation, and forward-pass
verification only. Model training is performed in Phase 7.
"""

import os
from typing import Tuple

# Reduce TensorFlow C++ startup log noise
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import tensorflow as tf


DEFAULT_CNN_INPUT_SHAPE: Tuple[int, int, int] = (28, 28, 1)
DEFAULT_NUM_CLASSES: int = 10
DEFAULT_LEARNING_RATE: float = 0.001


def build_cnn_model(
    input_shape: Tuple[int, int, int] = DEFAULT_CNN_INPUT_SHAPE,
    num_classes: int = DEFAULT_NUM_CLASSES,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> tf.keras.Model:
    """
    Builds and compiles a 2-block Convolutional Neural Network (CNN)
    for Fashion-MNIST classification.

    Why each layer is used:
    - Input(28, 28, 1): Preserves 2D spatial structure (height, width, grayscale channel).
    - Conv2D(32, 3x3, relu): Learns 32 low-level spatial filters (edges, corners, straps).
    - MaxPooling2D(2x2): Downsamples feature maps by half (26x26 -> 13x13), reducing
      parameters and adding small-shift tolerance.
    - Conv2D(64, 3x3, relu): Learns 64 higher-level pattern filters (collars, soles, sleeves).
    - MaxPooling2D(2x2): Further downsamples (11x11 -> 5x5), leaving 5x5x64 = 1600 features.
    - Flatten(): Converts 3D feature maps into a 1D vector for the classifier head.
    - Dense(128, relu): Combines extracted spatial features for classification.
    - Dropout(0.3): Drops 30% of dense connections during training to fight overfitting.
    - Dense(10, softmax): Outputs 10 class probabilities that sum to 1.0.

    Args:
        input_shape: 3D shape (height, width, channels). Default: (28, 28, 1).
        num_classes: Number of clothing categories. Default: 10.
        learning_rate: Step size for the Adam optimizer. Default: 0.001.

    Returns:
        Compiled tf.keras.Sequential model ready for training or inference.

    Raises:
        ValueError: If input_shape is invalid or num_classes < 2 or learning_rate <= 0.
    """
    if not isinstance(input_shape, tuple) or len(input_shape) != 3 or any(d <= 0 for d in input_shape):
        raise ValueError(
            f"input_shape for CNN must be a 3-element positive tuple like (28, 28, 1), got {input_shape}."
        )
    if num_classes < 2:
        raise ValueError(f"num_classes must be at least 2, got {num_classes}.")
    if learning_rate <= 0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}.")

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape, name="cnn_input"),
            tf.keras.layers.Conv2D(32, kernel_size=(3, 3), activation="relu", name="conv2d_1"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="maxpool_1"),
            tf.keras.layers.Conv2D(64, kernel_size=(3, 3), activation="relu", name="conv2d_2"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="maxpool_2"),
            tf.keras.layers.Flatten(name="flatten"),
            tf.keras.layers.Dense(128, activation="relu", name="dense_1"),
            tf.keras.layers.Dropout(0.3, name="dropout_1"),
            tf.keras.layers.Dense(num_classes, activation="softmax", name="output"),
        ],
        name="FashionMNIST_CNN",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        # Sparse loss pairs directly with integer labels [0..9] from Phase 5
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def verify_cnn_forward_pass(model: tf.keras.Model, batch_size: int = 1) -> Tuple[Tuple[int, ...], float]:
    """
    Runs a single dummy forward pass through the CNN to verify input/output shapes
    and softmax probability validity without training.

    Args:
        model: Compiled CNN Keras model.
        batch_size: Number of synthetic samples to test.

    Returns:
        (output_shape, first_sample_prob_sum)
    """
    _, h, w, c = model.input_shape
    dummy_input = np.random.default_rng(42).uniform(0.0, 1.0, size=(batch_size, h, w, c)).astype(np.float32)
    predictions = model(dummy_input, training=False).numpy()
    prob_sum = float(np.sum(predictions[0]))
    return predictions.shape, prob_sum


if __name__ == "__main__":
    cnn_model = build_cnn_model()
    print("\n" + "=" * 65)
    print("         FASHION-MNIST CNN MODEL SUMMARY (PHASE 6)")
    print("=" * 65)
    cnn_model.summary()
    out_shape, p_sum = verify_cnn_forward_pass(cnn_model, batch_size=1)
    print(f"\nForward pass verification (batch=1): output_shape={out_shape}, prob_sum={p_sum:.6f}")
    print(f"Total parameters: {cnn_model.count_params():,}")
    print("=" * 65 + "\n")
