"""
src/model_dnn.py — Deep Neural Network (DNN) Architecture
=========================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 6 — Model Development

This module defines and compiles the baseline Deep Neural Network (DNN)
architecture for classifying Fashion-MNIST images (10 classes).

Architecture (per docs/SYSTEM_ARCHITECTURE.md):
    Input (784,) -> Dense(512, ReLU) -> Dropout(0.2)
                 -> Dense(256, ReLU) -> Dropout(0.2)
                 -> Dense(128, ReLU)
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


DEFAULT_DNN_INPUT_SHAPE: Tuple[int, ...] = (784,)
DEFAULT_NUM_CLASSES: int = 10
DEFAULT_LEARNING_RATE: float = 0.001


def build_dnn_model(
    input_shape: Tuple[int, ...] = DEFAULT_DNN_INPUT_SHAPE,
    num_classes: int = DEFAULT_NUM_CLASSES,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> tf.keras.Model:
    """
    Builds and compiles a 4-layer Deep Neural Network (Multi-Layer Perceptron)
    for Fashion-MNIST classification.

    Why each layer is used:
    - Input(784,): Accepts flattened 28x28 grayscale pixel values normalized to [0, 1].
    - Dense(512/256/128, relu): Progressively compresses 784 pixel inputs into
      compact high-level representations. ReLU (max(0, x)) avoids vanishing gradients.
    - Dropout(0.2): Randomly disables 20% of neurons during training to reduce
      overfitting and prevent co-adaptation of weights.
    - Dense(10, softmax): Outputs 10 class probabilities that sum to 1.0.

    Args:
        input_shape: Shape of one flattened image sample. Default: (784,).
        num_classes: Number of clothing categories. Default: 10.
        learning_rate: Step size for the Adam optimizer. Default: 0.001.

    Returns:
        Compiled tf.keras.Sequential model ready for training or inference.

    Raises:
        ValueError: If input_shape is invalid or num_classes < 2 or learning_rate <= 0.
    """
    if not isinstance(input_shape, tuple) or len(input_shape) != 1 or input_shape[0] <= 0:
        raise ValueError(f"input_shape for DNN must be a 1-element positive tuple like (784,), got {input_shape}.")
    if num_classes < 2:
        raise ValueError(f"num_classes must be at least 2, got {num_classes}.")
    if learning_rate <= 0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}.")

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape, name="dnn_input"),
            tf.keras.layers.Dense(512, activation="relu", name="dense_1"),
            tf.keras.layers.Dropout(0.2, name="dropout_1"),
            tf.keras.layers.Dense(256, activation="relu", name="dense_2"),
            tf.keras.layers.Dropout(0.2, name="dropout_2"),
            tf.keras.layers.Dense(128, activation="relu", name="dense_3"),
            tf.keras.layers.Dense(num_classes, activation="softmax", name="output"),
        ],
        name="FashionMNIST_DNN",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        # Sparse loss pairs directly with integer labels [0..9] from Phase 5
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def verify_dnn_forward_pass(model: tf.keras.Model, batch_size: int = 1) -> Tuple[Tuple[int, ...], float]:
    """
    Runs a single dummy forward pass through the DNN to verify input/output shapes
    and softmax probability validity without training.

    Args:
        model: Compiled DNN Keras model.
        batch_size: Number of synthetic samples to test.

    Returns:
        (output_shape, first_sample_prob_sum)
    """
    input_dim = model.input_shape[1]
    dummy_input = np.random.default_rng(42).uniform(0.0, 1.0, size=(batch_size, input_dim)).astype(np.float32)
    predictions = model(dummy_input, training=False).numpy()
    prob_sum = float(np.sum(predictions[0]))
    return predictions.shape, prob_sum


if __name__ == "__main__":
    dnn_model = build_dnn_model()
    print("\n" + "=" * 65)
    print("         FASHION-MNIST DNN MODEL SUMMARY (PHASE 6)")
    print("=" * 65)
    dnn_model.summary()
    out_shape, p_sum = verify_dnn_forward_pass(dnn_model, batch_size=1)
    print(f"\nForward pass verification (batch=1): output_shape={out_shape}, prob_sum={p_sum:.6f}")
    print(f"Total parameters: {dnn_model.count_params():,}")
    print("=" * 65 + "\n")
