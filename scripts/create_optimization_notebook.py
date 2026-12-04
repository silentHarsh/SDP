"""
scripts/create_optimization_notebook.py
=======================================
Programmatically generates `notebooks/07_model_optimization.ipynb`
for Phase 9 — Model Optimization (validation-only, beginner-friendly).
"""

import os
import nbformat as nbf


def create_optimization_notebook() -> str:
    """Creates `notebooks/07_model_optimization.ipynb` and returns its path."""
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
"""# Phase 9: CNN Model Optimization on Fashion-MNIST
**Project:** AI Approach for Fashion Image Classification Using Neural Networks  
**Dataset:** Fashion-MNIST (54,000 Train / 6,000 Validation — Test Set Strictly Excluded)  
**Modules:** `src/model_cnn_optimized.py`, `src/optimization.py`

---

## 1. Introduction & Methodology
In **Phase 7**, our baseline CNN (`FashionMNIST_CNN`) achieved **92.10% validation accuracy** and **0.2284 validation loss** on the 6,000 validation images.

In **Phase 9**, we run controlled experiments to improve CNN validation performance and generalization using:
1. **Batch Normalization** — normalizes layer outputs per batch to stabilize and speed up learning.
2. **Dropout Optimization** (`0.2`, `0.3`, `0.4`) — tests different regularization strengths.
3. **Modest Data Augmentation** — applies small rotations and shifts *only* to training batches.
4. **Learning Rate Tuning** (`0.001`, `0.0005`, `0.0001`) — tests step sizes with `ReduceLROnPlateau`.
5. **Optimizer Comparison** (`Adam` vs `RMSprop`).

> **CRITICAL DATA LEAKAGE RULE:** The **10,000 held-out test images** were previously evaluated in Phase 8 and are **never** accessed in this notebook. All candidate comparisons use **validation metrics only**."""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 2. Import Required Libraries & Project Modules"""
        ),
        nbf.v4.new_code_cell(
"""import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

sys.path.insert(0, os.path.abspath(".."))
from src.preprocessing import load_processed_data
from src.model_cnn_optimized import build_optimized_cnn_model, verify_optimized_cnn_forward_pass
from src.optimization import BASELINE_CNN_METRICS, get_default_candidates

print(f"TensorFlow Version: {tf.__version__}")"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 3. Verify Train & Validation Splits (Test Set Isolated)
We load only `x_train_cnn`, `y_train`, `x_val_cnn`, and `y_val` from `data/processed/fashion_mnist_processed.npz`."""
        ),
        nbf.v4.new_code_cell(
"""data = load_processed_data(os.path.join("..", "data", "processed", "fashion_mnist_processed.npz"))
x_train = data["x_train_cnn"]
y_train = data["y_train"]
x_val = data["x_val_cnn"]
y_val = data["y_val"]
del data  # Ensure test arrays are not kept in memory

print(f"Training set:   {x_train.shape}, labels={y_train.shape}")
print(f"Validation set: {x_val.shape}, labels={y_val.shape}")"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 4. Phase 6/7 Baseline CNN Reference
Before comparing new candidates, we record the exact Phase 7 validation baseline."""
        ),
        nbf.v4.new_code_cell(
"""pd.DataFrame([BASELINE_CNN_METRICS])[[
    "name", "trainable_params", "epochs_completed", "best_epoch",
    "best_val_accuracy", "best_val_loss", "final_train_accuracy", "duration_seconds"
]]"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 5. Controlled Experiment Configurations (6 Candidates)
Each candidate varies a controlled set of optimization techniques so we can observe the effect of BatchNorm, Dropout, Data Augmentation, Learning Rate, and Optimizer choice."""
        ),
        nbf.v4.new_code_cell(
"""candidates = get_default_candidates()
cand_df = pd.DataFrame([vars(c) for c in candidates])
cand_df[["name", "use_batch_norm", "dense_dropout_rate", "conv_dropout_rate", "use_augmentation", "optimizer_name", "learning_rate"]]"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 6. Inspecting the Optimized CNN Architecture
Let's build a sample optimized CNN (`BatchNormalization` + `Dropout(0.3)`) and verify its layer structure and forward pass."""
        ),
        nbf.v4.new_code_cell(
"""sample_model = build_optimized_cnn_model(use_batch_norm=True, dense_dropout_rate=0.3, use_augmentation=False)
sample_model.summary()
shape, prob_sum, is_finite = verify_optimized_cnn_forward_pass(sample_model, batch_size=4)
print(f"Forward pass -> shape={shape}, prob_sum={prob_sum:.6f}, finite={is_finite}")"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 7. Validation Results Across All Candidates
We load the measured Phase 9 experiment results produced by `scripts/optimize_models.py` (`reports/optimization/optimization_comparison.csv`)."""
        ),
        nbf.v4.new_code_cell(
"""results_df = pd.read_csv(os.path.join("..", "reports", "optimization", "optimization_comparison.csv"))
display_cols = [
    "name", "use_batch_norm", "dense_dropout_rate", "use_augmentation",
    "optimizer_name", "learning_rate", "best_val_accuracy", "best_val_loss",
    "train_val_gap", "best_epoch", "epochs_completed", "duration_seconds"
]
results_df[display_cols].sort_values(by=["best_val_accuracy", "best_val_loss"], ascending=[False, True])"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 8. Candidate & Baseline Comparison Charts
We plot candidate validation accuracy and validation loss alongside the Phase 6/7 baseline (`92.10%` accuracy, `0.2284` loss)."""
        ),
        nbf.v4.new_code_cell(
"""fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

names = list(results_df["name"]) + ["baseline_cnn"]
accs = [v * 100 for v in results_df["best_val_accuracy"]] + [BASELINE_CNN_METRICS["best_val_accuracy"] * 100]
losses = list(results_df["best_val_loss"]) + [BASELINE_CNN_METRICS["best_val_loss"]]

axes[0].barh(names, accs, color=["#2e86ab"] * len(results_df) + ["#7f7f7f"])
axes[0].set_xlabel("Best Validation Accuracy (%)")
axes[0].set_title("Validation Accuracy Comparison")
axes[0].set_xlim(min(accs) - 1.5, max(accs) + 1.0)

axes[1].barh(names, losses, color=["#2e86ab"] * len(results_df) + ["#7f7f7f"])
axes[1].set_xlabel("Best Validation Loss (lower is better)")
axes[1].set_title("Validation Loss Comparison")

plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 9. Selected Best Model & Training Curves
We inspect `reports/optimization/best_hyperparameters.json` and plot the epoch-by-epoch training and validation curves of the winning model."""
        ),
        nbf.v4.new_code_cell(
"""with open(os.path.join("..", "reports", "optimization", "best_hyperparameters.json"), "r", encoding="utf-8") as f:
    best_info = json.load(f)

print("Selected Candidate:", best_info["selected_candidate"])
print("Description:", best_info["description"])
print("Selection Reason:", best_info["selection_reason"])
print("Baseline Comparison:", json.dumps(best_info["baseline_comparison"], indent=2))

best_hist_path = os.path.join("..", "reports", "optimization", "histories", f"{best_info['selected_candidate']}_history.csv")
hist_df = pd.read_csv(best_hist_path)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(hist_df["epoch"], hist_df["accuracy"], marker="o", label="Train Accuracy")
axes[0].plot(hist_df["epoch"], hist_df["val_accuracy"], marker="s", label="Validation Accuracy")
axes[0].set_title(f"{best_info['selected_candidate']} — Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].plot(hist_df["epoch"], hist_df["loss"], marker="o", label="Train Loss")
axes[1].plot(hist_df["epoch"], hist_df["val_loss"], marker="s", label="Validation Loss")
axes[1].set_title(f"{best_info['selected_candidate']} — Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 10. Verify Saved Optimized Checkpoint on Validation Samples
Finally, we load `models/checkpoints/cnn_optimized_best.keras` and verify its predictions on 8 validation images (still never touching the test set)."""
        ),
        nbf.v4.new_code_cell(
"""best_ckpt = os.path.join("..", "models", "checkpoints", "cnn_optimized_best.keras")
loaded_opt = tf.keras.models.load_model(best_ckpt)
val_probs = loaded_opt.predict(x_val[:8], verbose=0)
print("Prediction shape:", val_probs.shape)
print("All finite:", bool(np.all(np.isfinite(val_probs))))
print("Min/Max probability sum:", float(val_probs.sum(axis=1).min()), float(val_probs.sum(axis=1).max()))
print("Predicted classes:", val_probs.argmax(axis=1).tolist())
print("True val classes: ", y_val[:8].tolist())"""
        ),
    ]

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10",
        },
    }

    out_dir = "notebooks"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "07_model_optimization.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    return out_path


if __name__ == "__main__":
    path = create_optimization_notebook()
    print(f"Generated notebook: {path}")
