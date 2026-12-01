"""
scripts/train_models.py — Full Model Training Script (Phase 7)
==============================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 7 — Model Training

Loads the preprocessed Fashion-MNIST training (54,000) and validation (6,000)
splits, trains both DNN and CNN independently, saves checkpoints, CSV histories,
PNG training curves, and markdown training reports.

CRITICAL DATA LEAKAGE RULE:
    The 10,000 test images are NEVER loaded or used in this script.

Example usage:
    python scripts/train_models.py --epochs 20 --batch-size 128 --seed 42
"""

import os
import sys
import argparse
from typing import Any, Dict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np

from src.preprocessing import load_processed_data, run_full_preprocessing_pipeline
from src.training import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_SEED,
    plot_training_curves,
    save_training_history_csv,
    train_cnn,
    train_dnn,
    validate_training_config,
)


def _write_single_model_report(
    report_path: str,
    model_title: str,
    arch_summary: str,
    results: Dict[str, Any],
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> None:
    """Writes an individual markdown training report using actual measured metrics."""
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    early_stopped = results["epochs_completed"] < epochs
    stop_note = (
        f"Yes (stopped at epoch {results['epochs_completed']}/{epochs}; best weights restored from epoch {results['best_epoch']})"
        if early_stopped
        else f"No (ran all {epochs} epochs; best weights at epoch {results['best_epoch']})"
    )

    content = f"""# {model_title} — Training Report (Phase 7)

> **Note:** All metrics below are **training and validation metrics** only. The 10,000 test images remain strictly untouched until Phase 8.

## Configuration
- **Architecture:** {arch_summary}
- **Max Epochs:** {epochs}
- **Batch Size:** {batch_size}
- **Initial Learning Rate:** {learning_rate} (Adam)
- **Random Seed:** {seed}
- **Early Stopping:** {stop_note}

## Measured Results
| Metric | Value |
| :--- | :--- |
| **Epochs Completed** | {results['epochs_completed']} / {epochs} |
| **Best Epoch (min `val_loss`)** | {results['best_epoch']} |
| **Best Validation Accuracy** | {results['best_val_accuracy'] * 100:.2f}% |
| **Validation Accuracy at Best Loss** | {results['val_accuracy_at_best_loss'] * 100:.2f}% |
| **Best Validation Loss** | {results['best_val_loss']:.4f} |
| **Final Training Accuracy** | {results['final_train_accuracy'] * 100:.2f}% |
| **Final Training Loss** | {results['final_train_loss']:.4f} |
| **Training Duration** | {results['duration_seconds']:.2f} seconds |
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content)


def _write_comparison_report(
    report_path: str,
    dnn_res: Dict[str, Any],
    cnn_res: Dict[str, Any],
    dnn_params: int,
    cnn_params: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> None:
    """Writes reports/training/training_comparison.md from actual measured training runs."""
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)

    dnn_gap = (dnn_res["final_train_accuracy"] - dnn_res["best_val_accuracy"]) * 100
    cnn_gap = (cnn_res["final_train_accuracy"] - cnn_res["best_val_accuracy"]) * 100
    val_diff = (cnn_res["best_val_accuracy"] - dnn_res["best_val_accuracy"]) * 100

    content = f"""# Phase 7 — DNN vs. CNN Training Comparison Report

> **Important:** All metrics in this report are measured on the **54,000 training** and **6,000 validation** splits. The **10,000 test images** were not accessed during Phase 7 and remain strictly reserved for Phase 8 evaluation.

---

## 1. Project Introduction
This project classifies Fashion-MNIST garment images into 10 categories using neural networks. In Phase 7, we independently trained our two Phase 6 architectures—a baseline Deep Neural Network (DNN) and a Convolutional Neural Network (CNN)—and recorded their learning behavior on the validation split.

## 2. Dataset & Train/Validation Split
- **Dataset:** Fashion-MNIST (10 classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot)
- **Training Split:** `54,000` images (90% stratified, `seed=42`, normalized `[0.0, 1.0]` `float32`)
- **Validation Split:** `6,000` images (10% stratified, `seed=42`, normalized `[0.0, 1.0]` `float32`)
- **Test Split:** `10,000` images — **completely untouched** in Phase 7

## 3. Architecture Summaries
- **DNN (`FashionMNIST_DNN`):** `Input(784) -> Dense(512, ReLU) -> Dropout(0.2) -> Dense(256, ReLU) -> Dropout(0.2) -> Dense(128, ReLU) -> Dense(10, Softmax)` (`{dnn_params:,}` parameters)
- **CNN (`FashionMNIST_CNN`):** `Input(28, 28, 1) -> Conv2D(32, 3x3, ReLU) -> MaxPooling2D(2x2) -> Conv2D(64, 3x3, ReLU) -> MaxPooling2D(2x2) -> Flatten -> Dense(128, ReLU) -> Dropout(0.3) -> Dense(10, Softmax)` (`{cnn_params:,}` parameters)

## 4. Training Configuration
- **Max Epochs:** `{epochs}`
- **Batch Size:** `{batch_size}`
- **Optimizer:** `Adam (learning_rate={learning_rate})`
- **Loss Function:** `sparse_categorical_crossentropy`
- **Random Seed:** `{seed}`
- **Callbacks:**
  - `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`
  - `ModelCheckpoint(monitor="val_loss", save_best_only=True)`
  - `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6)`

## 5. Measured Training & Validation Results

| Metric | DNN (`FashionMNIST_DNN`) | CNN (`FashionMNIST_CNN`) |
| :--- | :---: | :---: |
| **Trainable Parameters** | `{dnn_params:,}` | `{cnn_params:,}` |
| **Epochs Completed** | `{dnn_res['epochs_completed']} / {epochs}` | `{cnn_res['epochs_completed']} / {epochs}` |
| **Best Epoch (min `val_loss`)** | `{dnn_res['best_epoch']}` | `{cnn_res['best_epoch']}` |
| **Best Validation Accuracy** | `{dnn_res['best_val_accuracy'] * 100:.2f}%` | `{cnn_res['best_val_accuracy'] * 100:.2f}%` |
| **Best Validation Loss** | `{dnn_res['best_val_loss']:.4f}` | `{cnn_res['best_val_loss']:.4f}` |
| **Final Training Accuracy** | `{dnn_res['final_train_accuracy'] * 100:.2f}%` | `{cnn_res['final_train_accuracy'] * 100:.2f}%` |
| **Final Training Loss** | `{dnn_res['final_train_loss']:.4f}` | `{cnn_res['final_train_loss']:.4f}` |
| **Training Duration** | `{dnn_res['duration_seconds']:.2f}s` | `{cnn_res['duration_seconds']:.2f}s` |

## 6. Observations from Training Curves
- **Visualizations:**
  - DNN Accuracy: [`figures/dnn_accuracy.png`](figures/dnn_accuracy.png) | DNN Loss: [`figures/dnn_loss.png`](figures/dnn_loss.png)
  - CNN Accuracy: [`figures/cnn_accuracy.png`](figures/cnn_accuracy.png) | CNN Loss: [`figures/cnn_loss.png`](figures/cnn_loss.png)
- **Validation Performance Comparison:** On the 6,000-image validation split, the CNN achieved `{cnn_res['best_val_accuracy'] * 100:.2f}%` vs. `{dnn_res['best_val_accuracy'] * 100:.2f}%` for the DNN (a `{val_diff:+.2f}%` validation accuracy difference), while using `{dnn_params - cnn_params:,}` fewer parameters.
- **Overfitting / Underfitting Check:** The train-minus-best-validation accuracy gap is `{dnn_gap:+.2f}%` for the DNN and `{cnn_gap:+.2f}%` for the CNN. `Dropout`, `EarlyStopping`, and `ReduceLROnPlateau` kept validation loss controlled without runaway divergence.

## 7. Limitations & Next Steps
- **Preliminary Nature:** Validation metrics indicate strong learning, but **final model comparison and generalization claims must wait for Phase 8**, where both saved models will be evaluated on the untouched 10,000-image test set (confusion matrices, per-class precision/recall/F1).
- **Next Phase (Phase 8):** Run full test-set evaluation on `models/dnn_model.keras` and `models/cnn_model.keras`.
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DNN and CNN on Fashion-MNIST (Phase 7).")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Max training epochs (default: 20)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size (default: 128)")
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE, help="Initial Adam LR (default: 0.001)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42)")
    parser.add_argument("--tensorboard", action="store_true", help="Enable TensorBoard logging")
    args = parser.parse_args()

    validate_training_config(args.epochs, args.batch_size, args.learning_rate, args.seed)

    processed_path = os.path.join("data", "processed", "fashion_mnist_processed.npz")
    if os.path.exists(processed_path):
        data = load_processed_data(processed_path)
    else:
        data = run_full_preprocessing_pipeline(random_state=args.seed, save_output=True)

    # Extract ONLY train and validation splits (NEVER touch test set in Phase 7)
    x_train_dnn = data["x_train_dnn"]
    x_val_dnn = data["x_val_dnn"]
    x_train_cnn = data["x_train_cnn"]
    x_val_cnn = data["x_val_cnn"]
    y_train = data["y_train"]
    y_val = data["y_val"]

    assert x_train_dnn.shape == (54000, 784), f"Unexpected x_train_dnn shape: {x_train_dnn.shape}"
    assert x_val_dnn.shape == (6000, 784), f"Unexpected x_val_dnn shape: {x_val_dnn.shape}"
    assert x_train_cnn.shape == (54000, 28, 28, 1), f"Unexpected x_train_cnn shape: {x_train_cnn.shape}"
    assert x_val_cnn.shape == (6000, 28, 28, 1), f"Unexpected x_val_cnn shape: {x_val_cnn.shape}"
    assert y_train.shape == (54000,) and y_val.shape == (6000,)

    print("\n" + "=" * 65)
    print("  PHASE 7: TRAINING DNN AND CNN ON FASHION-MNIST")
    print(f"  Epochs={args.epochs} | Batch Size={args.batch_size} | LR={args.learning_rate} | Seed={args.seed}")
    print("  Test set (10,000 images): STRICTLY UNTOUCHED")
    print("=" * 65 + "\n")

    # 1. Train DNN
    dnn_ckpt = os.path.join("models", "checkpoints", "dnn_best.keras")
    dnn_tb = os.path.join("tensorboard_logs", "dnn") if args.tensorboard else None
    dnn_model, dnn_results = train_dnn(
        x_train=x_train_dnn,
        y_train=y_train,
        x_val=x_val_dnn,
        y_val=y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        checkpoint_path=dnn_ckpt,
        tensorboard_dir=dnn_tb,
        verbose=2,
    )
    dnn_final_path = os.path.join("models", "dnn_model.keras")
    dnn_model.save(dnn_final_path)

    save_training_history_csv(dnn_results["history"], os.path.join("reports", "training", "dnn_training_history.csv"))
    plot_training_curves(
        dnn_results["history"],
        "DNN (FashionMNIST_DNN)",
        os.path.join("reports", "training", "figures", "dnn_accuracy.png"),
        os.path.join("reports", "training", "figures", "dnn_loss.png"),
    )
    _write_single_model_report(
        os.path.join("reports", "training", "dnn_training_report.md"),
        "DNN (FashionMNIST_DNN)",
        "Input(784) -> Dense(512) -> Dropout(0.2) -> Dense(256) -> Dropout(0.2) -> Dense(128) -> Dense(10)",
        dnn_results,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.seed,
    )

    # 2. Train CNN independently
    cnn_ckpt = os.path.join("models", "checkpoints", "cnn_best.keras")
    cnn_tb = os.path.join("tensorboard_logs", "cnn") if args.tensorboard else None
    cnn_model, cnn_results = train_cnn(
        x_train=x_train_cnn,
        y_train=y_train,
        x_val=x_val_cnn,
        y_val=y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        checkpoint_path=cnn_ckpt,
        tensorboard_dir=cnn_tb,
        verbose=2,
    )
    cnn_final_path = os.path.join("models", "cnn_model.keras")
    cnn_model.save(cnn_final_path)

    save_training_history_csv(cnn_results["history"], os.path.join("reports", "training", "cnn_training_history.csv"))
    plot_training_curves(
        cnn_results["history"],
        "CNN (FashionMNIST_CNN)",
        os.path.join("reports", "training", "figures", "cnn_accuracy.png"),
        os.path.join("reports", "training", "figures", "cnn_loss.png"),
    )
    _write_single_model_report(
        os.path.join("reports", "training", "cnn_training_report.md"),
        "CNN (FashionMNIST_CNN)",
        "Input(28,28,1) -> Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool -> Flatten -> Dense(128) -> Dropout(0.3) -> Dense(10)",
        cnn_results,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.seed,
    )

    _write_comparison_report(
        os.path.join("reports", "training", "training_comparison.md"),
        dnn_results,
        cnn_results,
        dnn_model.count_params(),
        cnn_model.count_params(),
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.seed,
    )

    print("\n" + "=" * 65)
    print("  TRAINING SUMMARY (VALIDATION SPLIT ONLY)")
    print("=" * 65)
    print(f"  DNN | Epochs: {dnn_results['epochs_completed']}/{args.epochs} | Best Val Acc: {dnn_results['best_val_accuracy']*100:.2f}% | Best Val Loss: {dnn_results['best_val_loss']:.4f} | Time: {dnn_results['duration_seconds']:.2f}s")
    print(f"  CNN | Epochs: {cnn_results['epochs_completed']}/{args.epochs} | Best Val Acc: {cnn_results['best_val_accuracy']*100:.2f}% | Best Val Loss: {cnn_results['best_val_loss']:.4f} | Time: {cnn_results['duration_seconds']:.2f}s")
    print(f"  Saved DNN: {dnn_final_path} (checkpoint: {dnn_ckpt})")
    print(f"  Saved CNN: {cnn_final_path} (checkpoint: {cnn_ckpt})")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
