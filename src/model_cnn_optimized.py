"""
src/model_cnn_optimized.py — Optimized Convolutional Neural Network (Phase 9)
===========================================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 9 — Model Optimization

This module defines a configurable, optimized Convolutional Neural Network (CNN)
for Fashion-MNIST classification (10 classes). It extends the Phase 6 baseline
CNN (`src/model_cnn.py`) without modifying it, adding support for:
- Batch Normalization (stabilizes and accelerates training)
- Configurable Dropout rates (0.2, 0.3, 0.4, etc.)
- Optional training-only Data Augmentation (modest rotation & translation)
- Configurable Optimizers (Adam, RMSprop, SGD) and Learning Rates

Note:
    The original Phase 6 baseline (`src/model_cnn.py`) and its Phase 7/8
    checkpoints remain completely untouched.
"""

import os
from typing import Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import tensorflow as tf


DEFAULT_CNN_INPUT_SHAPE: Tuple[int, int, int] = (28, 28, 1)
DEFAULT_NUM_CLASSES: int = 10
DEFAULT_LEARNING_RATE: float = 0.001
SUPPORTED_OPTIMIZERS = ("adam", "rmsprop", "sgd")


def validate_optimized_cnn_config(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    learning_rate: float,
    dense_dropout_rate: float,
    conv_dropout_rate: float,
    optimizer_name: str,
) -> None:
    """
    Validates configuration parameters for the optimized CNN.

    Raises:
        ValueError: If any parameter is outside valid bounds.
    """
    if (
        not isinstance(input_shape, tuple)
        or len(input_shape) != 3
        or any(not isinstance(d, int) or d <= 0 for d in input_shape)
    ):
        raise ValueError(
            f"input_shape must be a 3-element positive integer tuple like (28, 28, 1), got {input_shape}."
        )
    if not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError(f"num_classes must be an integer >= 2, got {num_classes}.")
    if learning_rate <= 0:
        raise ValueError(f"learning_rate must be positive (> 0), got {learning_rate}.")
    if not (0.0 <= dense_dropout_rate < 1.0):
        raise ValueError(
            f"dense_dropout_rate must be in [0.0, 1.0), got {dense_dropout_rate}."
        )
    if not (0.0 <= conv_dropout_rate < 1.0):
        raise ValueError(
            f"conv_dropout_rate must be in [0.0, 1.0), got {conv_dropout_rate}."
        )
    if optimizer_name.lower() not in SUPPORTED_OPTIMIZERS:
        raise ValueError(
            f"optimizer_name must be one of {SUPPORTED_OPTIMIZERS}, got '{optimizer_name}'."
        )


def _create_optimizer(optimizer_name: str, learning_rate: float) -> tf.keras.optimizers.Optimizer:
    """Creates a Keras optimizer instance from its string name."""
    name = optimizer_name.lower()
    if name == "adam":
        return tf.keras.optimizers.Adam(learning_rate=learning_rate)
    if name == "rmsprop":
        return tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
    if name == "sgd":
        return tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def build_optimized_cnn_model(
    input_shape: Tuple[int, int, int] = DEFAULT_CNN_INPUT_SHAPE,
    num_classes: int = DEFAULT_NUM_CLASSES,
    use_batch_norm: bool = True,
    dense_dropout_rate: float = 0.3,
    conv_dropout_rate: float = 0.0,
    use_augmentation: bool = False,
    rotation_factor: float = 0.03,
    translation_factor: float = 0.05,
    optimizer_name: str = "adam",
    learning_rate: float = DEFAULT_LEARNING_RATE,
    model_name: str = "FashionMNIST_CNN_Optimized",
) -> tf.keras.Model:
    """
    Builds and compiles an optimized 2-block CNN for Fashion-MNIST.

    Key improvements over the Phase 6 baseline:
    1. Padding='same' in Conv2D layers preserves edge features (collars, hems, straps).
    2. Optional BatchNormalization after Conv2D and Dense layers normalizes
       activations per mini-batch, reducing internal covariate shift and
       allowing faster, steadier convergence.
    3. Optional training-only Data Augmentation (small rotations and shifts)
       that automatically turns off during validation and inference.
    4. Configurable Dropout and Optimizer for controlled Phase 9 experiments.

    Args:
        input_shape: 3D shape (height, width, channels). Default: (28, 28, 1).
        num_classes: Number of clothing categories. Default: 10.
        use_batch_norm: Whether to add BatchNormalization layers. Default: True.
        dense_dropout_rate: Dropout rate before output layer. Default: 0.3.
        conv_dropout_rate: Optional Dropout after MaxPooling2D blocks. Default: 0.0.
        use_augmentation: Whether to apply modest training-only augmentation. Default: False.
        rotation_factor: Max rotation fraction of 2*pi (0.03 ~ +/-10.8 deg).
        translation_factor: Max horizontal/vertical shift fraction (0.05 ~ +/-1.4 px).
        optimizer_name: One of 'adam', 'rmsprop', 'sgd'. Default: 'adam'.
        learning_rate: Initial optimizer learning rate. Default: 0.001.
        model_name: Keras model name.

    Returns:
        Compiled tf.keras.Sequential model.
    """
    validate_optimized_cnn_config(
        input_shape=input_shape,
        num_classes=num_classes,
        learning_rate=learning_rate,
        dense_dropout_rate=dense_dropout_rate,
        conv_dropout_rate=conv_dropout_rate,
        optimizer_name=optimizer_name,
    )

    layers = [tf.keras.layers.Input(shape=input_shape, name="cnn_opt_input")]

    if use_augmentation:
        # Keras preprocessing augmentation layers are active ONLY when training=True.
        # Validation and inference batches pass through unchanged.
        layers.append(
            tf.keras.layers.RandomRotation(
                factor=rotation_factor,
                fill_mode="constant",
                fill_value=0.0,
                seed=42,
                name="aug_random_rotation",
            )
        )
        layers.append(
            tf.keras.layers.RandomTranslation(
                height_factor=translation_factor,
                width_factor=translation_factor,
                fill_mode="constant",
                fill_value=0.0,
                seed=42,
                name="aug_random_translation",
            )
        )

    # Convolutional Block 1: 32 filters
    layers.append(
        tf.keras.layers.Conv2D(
            32,
            kernel_size=(3, 3),
            padding="same",
            use_bias=not use_batch_norm,
            name="conv2d_1",
        )
    )
    if use_batch_norm:
        layers.append(tf.keras.layers.BatchNormalization(name="bn_1"))
    layers.append(tf.keras.layers.Activation("relu", name="relu_1"))
    layers.append(tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="maxpool_1"))
    if conv_dropout_rate > 0.0:
        layers.append(tf.keras.layers.Dropout(conv_dropout_rate, name="conv_dropout_1"))

    # Convolutional Block 2: 64 filters
    layers.append(
        tf.keras.layers.Conv2D(
            64,
            kernel_size=(3, 3),
            padding="same",
            use_bias=not use_batch_norm,
            name="conv2d_2",
        )
    )
    if use_batch_norm:
        layers.append(tf.keras.layers.BatchNormalization(name="bn_2"))
    layers.append(tf.keras.layers.Activation("relu", name="relu_2"))
    layers.append(tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="maxpool_2"))
    if conv_dropout_rate > 0.0:
        layers.append(tf.keras.layers.Dropout(conv_dropout_rate, name="conv_dropout_2"))

    # Classification Head
    layers.append(tf.keras.layers.Flatten(name="flatten"))
    layers.append(
        tf.keras.layers.Dense(
            128,
            use_bias=not use_batch_norm,
            name="dense_1",
        )
    )
    if use_batch_norm:
        layers.append(tf.keras.layers.BatchNormalization(name="bn_dense"))
    layers.append(tf.keras.layers.Activation("relu", name="relu_dense"))
    if dense_dropout_rate > 0.0:
        layers.append(tf.keras.layers.Dropout(dense_dropout_rate, name="dropout_dense"))
    layers.append(tf.keras.layers.Dense(num_classes, activation="softmax", name="output"))

    model = tf.keras.Sequential(layers, name=model_name)
    optimizer = _create_optimizer(optimizer_name, learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def verify_optimized_cnn_forward_pass(
    model: tf.keras.Model,
    batch_size: int = 2,
) -> Tuple[Tuple[int, ...], float, bool]:
    """
    Runs a synthetic forward pass to verify output shape, finite values,
    and softmax probability sums.

    Args:
        model: Compiled optimized CNN model.
        batch_size: Synthetic batch size.

    Returns:
        (output_shape, first_sample_prob_sum, all_finite)
    """
    _, h, w, c = model.input_shape
    dummy_input = np.random.default_rng(42).uniform(0.0, 1.0, size=(batch_size, h, w, c)).astype(np.float32)
    predictions = model(dummy_input, training=False).numpy()
    prob_sum = float(np.sum(predictions[0]))
    all_finite = bool(np.all(np.isfinite(predictions)))
    return predictions.shape, prob_sum, all_finite


if __name__ == "__main__":
    cnn_opt = build_optimized_cnn_model()
    cnn_opt.summary()
    shape, psum, is_finite = verify_optimized_cnn_forward_pass(cnn_opt, batch_size=4)
    print(f"Forward pass -> shape={shape}, prob_sum={psum:.6f}, finite={is_finite}")
