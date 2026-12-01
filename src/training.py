"""
src/training.py — Model Training Pipeline for DNN and CNN
=========================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 7 — Model Training

This module provides clean, modular, reproducible training utilities for the
Phase 6 DNN and CNN architectures using TensorFlow/Keras.

CRITICAL DATA LEAKAGE RULE:
    This module trains ONLY on the 54,000 training images and validates ONLY on
    the 6,000 validation images. The 10,000 test images must NEVER be passed
    into training or validation. Test evaluation is reserved for Phase 8.
"""

import os
import sys
import time
import random
import logging
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is on sys.path for direct module execution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from src.model_dnn import build_dnn_model
from src.model_cnn import build_cnn_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_EPOCHS = 20
DEFAULT_BATCH_SIZE = 128
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_SEED = 42


def set_reproducible_seed(seed: int = DEFAULT_SEED) -> None:
    """
    Fixes Python, NumPy, and TensorFlow random seeds for reproducible training.

    Args:
        seed: Non-negative integer random seed.
    """
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed}.")
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def validate_training_config(
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> None:
    """
    Validates training hyperparameters before launching model training.

    Raises:
        ValueError: If any hyperparameter is outside valid bounds.
    """
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"epochs must be a positive integer >= 1, got {epochs}.")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer >= 1, got {batch_size}.")
    if learning_rate <= 0:
        raise ValueError(f"learning_rate must be positive (> 0), got {learning_rate}.")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer >= 0, got {seed}.")


def create_training_callbacks(
    checkpoint_path: str,
    tensorboard_dir: Optional[str] = None,
    early_stopping_patience: int = 5,
    reduce_lr_patience: int = 3,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
) -> List[tf.keras.callbacks.Callback]:
    """
    Creates standard Keras training callbacks:
    1. EarlyStopping: stops training when validation loss stops improving.
    2. ModelCheckpoint: saves the best weights seen so far based on val_loss.
    3. ReduceLROnPlateau: halves the learning rate when validation loss plateaus.
    4. TensorBoard (optional): logs scalar metrics if tensorboard_dir is provided.

    Args:
        checkpoint_path: File path where the best model checkpoint is saved.
        tensorboard_dir: Optional directory for TensorBoard logs.
        early_stopping_patience: Epochs without val_loss improvement before stopping.
        reduce_lr_patience: Epochs without val_loss improvement before reducing LR.
        reduce_lr_factor: Factor by which learning rate is multiplied.
        min_lr: Lower bound on the learning rate.

    Returns:
        List of configured Keras Callback instances.
    """
    if not checkpoint_path:
        raise ValueError("checkpoint_path must be a non-empty file path.")

    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)

    callbacks: List[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=reduce_lr_factor,
            patience=reduce_lr_patience,
            min_lr=min_lr,
            verbose=1,
        ),
    ]

    if tensorboard_dir:
        os.makedirs(tensorboard_dir, exist_ok=True)
        callbacks.append(
            tf.keras.callbacks.TensorBoard(log_dir=tensorboard_dir, histogram_freq=0)
        )

    return callbacks


def train_model(
    model: tf.keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    checkpoint_path: str,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    tensorboard_dir: Optional[str] = None,
    verbose: int = 1,
) -> Tuple[tf.keras.Model, Dict[str, Any]]:
    """
    Trains a compiled Keras model using training and validation splits only.

    Args:
        model: Compiled tf.keras.Model (DNN or CNN).
        x_train: Normalized training images.
        y_train: Integer training labels [0..9].
        x_val: Normalized validation images.
        y_val: Integer validation labels [0..9].
        checkpoint_path: Path to save the best model checkpoint.
        epochs: Maximum number of training epochs.
        batch_size: Number of samples per gradient update.
        seed: Reproducible random seed.
        tensorboard_dir: Optional TensorBoard log directory.
        verbose: Keras verbosity level (0, 1, or 2).

    Returns:
        Tuple of (trained_model, results_dict) where results_dict contains:
        - history: Dict[str, List[float]]
        - epochs_completed: int
        - best_epoch: int (1-indexed epoch with lowest val_loss)
        - best_val_loss: float
        - best_val_accuracy: float
        - final_train_accuracy: float
        - final_train_loss: float
        - duration_seconds: float
        - checkpoint_path: str
    """
    if len(x_train) != len(y_train):
        raise ValueError(f"x_train ({len(x_train)}) and y_train ({len(y_train)}) lengths do not match.")
    if len(x_val) != len(y_val):
        raise ValueError(f"x_val ({len(x_val)}) and y_val ({len(y_val)}) lengths do not match.")
    if epochs < 1 or not isinstance(epochs, int):
        raise ValueError(f"epochs must be a positive integer >= 1, got {epochs}.")
    if batch_size < 1 or not isinstance(batch_size, int):
        raise ValueError(f"batch_size must be a positive integer >= 1, got {batch_size}.")

    set_reproducible_seed(seed)
    callbacks = create_training_callbacks(
        checkpoint_path=checkpoint_path,
        tensorboard_dir=tensorboard_dir,
    )

    logger.info(
        "Starting training for %s (epochs=%d, batch_size=%d, seed=%d, train=%d, val=%d)...",
        model.name, epochs, batch_size, seed, len(x_train), len(x_val),
    )

    start_time = time.perf_counter()
    keras_history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=verbose,
    )
    duration_seconds = time.perf_counter() - start_time

    # Convert numpy float values in history to plain Python floats for clean serialization
    history_dict: Dict[str, List[float]] = {
        metric: [float(v) for v in values]
        for metric, values in keras_history.history.items()
    }

    val_losses = history_dict["val_loss"]
    val_accs = history_dict["val_accuracy"]
    best_idx = int(np.argmin(val_losses))

    results: Dict[str, Any] = {
        "model_name": model.name,
        "history": history_dict,
        "epochs_configured": epochs,
        "epochs_completed": len(val_losses),
        "best_epoch": best_idx + 1,
        "best_val_loss": float(val_losses[best_idx]),
        "best_val_accuracy": float(max(val_accs)),
        "val_accuracy_at_best_loss": float(val_accs[best_idx]),
        "final_train_accuracy": float(history_dict["accuracy"][-1]),
        "final_train_loss": float(history_dict["loss"][-1]),
        "duration_seconds": float(duration_seconds),
        "checkpoint_path": os.path.abspath(checkpoint_path),
    }

    logger.info(
        "Finished %s in %.2fs | Epochs: %d/%d | Best val_acc: %.4f | Best val_loss: %.4f (epoch %d)",
        model.name,
        duration_seconds,
        results["epochs_completed"],
        epochs,
        results["best_val_accuracy"],
        results["best_val_loss"],
        results["best_epoch"],
    )
    return model, results


def train_dnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    seed: int = DEFAULT_SEED,
    checkpoint_path: str = "models/checkpoints/dnn_best.keras",
    tensorboard_dir: Optional[str] = None,
    verbose: int = 1,
) -> Tuple[tf.keras.Model, Dict[str, Any]]:
    """
    Builds the Phase 6 DNN model and trains it on the flattened (N, 784) dataset.
    """
    validate_training_config(epochs, batch_size, learning_rate, seed)
    set_reproducible_seed(seed)
    model = build_dnn_model(learning_rate=learning_rate)
    return train_model(
        model=model,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        checkpoint_path=checkpoint_path,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        tensorboard_dir=tensorboard_dir,
        verbose=verbose,
    )


def train_cnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    seed: int = DEFAULT_SEED,
    checkpoint_path: str = "models/checkpoints/cnn_best.keras",
    tensorboard_dir: Optional[str] = None,
    verbose: int = 1,
) -> Tuple[tf.keras.Model, Dict[str, Any]]:
    """
    Builds the Phase 6 CNN model and trains it on the 4D (N, 28, 28, 1) dataset.
    """
    validate_training_config(epochs, batch_size, learning_rate, seed)
    set_reproducible_seed(seed)
    model = build_cnn_model(learning_rate=learning_rate)
    return train_model(
        model=model,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        checkpoint_path=checkpoint_path,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        tensorboard_dir=tensorboard_dir,
        verbose=verbose,
    )


def save_training_history_csv(history_dict: Dict[str, List[float]], csv_path: str) -> str:
    """
    Saves epoch-by-epoch training metrics to a CSV file.
    """
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    num_epochs = len(history_dict["loss"])
    df = pd.DataFrame({"epoch": list(range(1, num_epochs + 1)), **history_dict})
    df.to_csv(csv_path, index=False)
    logger.info("Saved training history CSV to: %s", csv_path)
    return os.path.abspath(csv_path)


def plot_training_curves(
    history_dict: Dict[str, List[float]],
    model_label: str,
    accuracy_plot_path: str,
    loss_plot_path: str,
) -> Tuple[str, str]:
    """
    Generates and saves Accuracy and Loss training curves as PNG images.
    Handles early stopping dynamically based on actual completed epochs.
    """
    for path in (accuracy_plot_path, loss_plot_path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    epochs_range = list(range(1, len(history_dict["accuracy"]) + 1))

    # 1. Accuracy Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs_range, history_dict["accuracy"], marker="o", linewidth=2, label="Training Accuracy")
    ax.plot(epochs_range, history_dict["val_accuracy"], marker="s", linewidth=2, label="Validation Accuracy")
    ax.set_title(f"{model_label} — Training vs. Validation Accuracy", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_xticks(epochs_range)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    fig.savefig(accuracy_plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. Loss Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs_range, history_dict["loss"], marker="o", linewidth=2, label="Training Loss")
    ax.plot(epochs_range, history_dict["val_loss"], marker="s", linewidth=2, label="Validation Loss")
    ax.set_title(f"{model_label} — Training vs. Validation Loss", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Loss (Sparse Categorical Cross-Entropy)", fontsize=11)
    ax.set_xticks(epochs_range)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=10)
    plt.tight_layout()
    fig.savefig(loss_plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    logger.info("Saved %s plots: %s, %s", model_label, accuracy_plot_path, loss_plot_path)
    return os.path.abspath(accuracy_plot_path), os.path.abspath(loss_plot_path)
