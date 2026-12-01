"""
scripts/create_training_notebook.py
Builds notebooks/05_model_training.ipynb programmatically using nbformat
with all 15 required sections for Phase 7.
"""

import os
import nbformat as nbf


def create_training_notebook():
    """Creates notebooks/05_model_training.ipynb reusing src/training.py."""
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
"""# Phase 7: Model Training — DNN & CNN on Fashion-MNIST
**Project:** AI Approach for Fashion Image Classification Using Neural Networks  
**Dataset:** Fashion-MNIST (54,000 Train / 6,000 Validation)  
**Modules:** `src/preprocessing.py`, `src/model_dnn.py`, `src/model_cnn.py`, `src/training.py`

---

## 1. Introduction to Model Training
In Phase 6, we designed and compiled two neural networks:
1. **DNN (`FashionMNIST_DNN`)**: Flattened 784-pixel input with 3 Dense layers + Dropout.
2. **CNN (`FashionMNIST_CNN`)**: 2D image input `(28, 28, 1)` with 2 Conv2D + MaxPooling blocks + Dense + Dropout.

In **Phase 7**, we train both models on the **54,000 training images** and monitor progress on the **6,000 validation images**.

> **CRITICAL DATA LEAKAGE RULE:** The 10,000 test images are **never** loaded or used in this notebook. Test evaluation belongs strictly to Phase 8."""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 2. Import Required Libraries
We reuse our project modules (`src/preprocessing.py` and `src/training.py`) so notebook and script training stay 100% consistent."""
        ),
        nbf.v4.new_code_cell(
"""import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

sys.path.insert(0, os.path.abspath(".."))
from src.preprocessing import load_processed_data, run_full_preprocessing_pipeline
from src.training import (
    set_reproducible_seed,
    create_training_callbacks,
    train_dnn,
    train_cnn,
    save_training_history_csv,
    plot_training_curves,
)

print(f"TensorFlow Version: {tf.__version__}")"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 3. Load Preprocessed Fashion-MNIST Data
We load `data/processed/fashion_mnist_processed.npz` (generated in Phase 5) and extract **only** the training and validation arrays."""
        ),
        nbf.v4.new_code_cell(
"""processed_path = os.path.abspath(os.path.join("..", "data", "processed", "fashion_mnist_processed.npz"))
if os.path.exists(processed_path):
    data = load_processed_data(processed_path)
else:
    data = run_full_preprocessing_pipeline(random_state=42, save_output=True, output_dir=os.path.abspath(os.path.join("..", "data", "processed")))

x_train_dnn = data["x_train_dnn"]
x_val_dnn   = data["x_val_dnn"]
x_train_cnn = data["x_train_cnn"]
x_val_cnn   = data["x_val_cnn"]
y_train     = data["y_train"]
y_val       = data["y_val"]"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 4. Understand Training and Validation Datasets
Let's verify that we have 54,000 training samples and 6,000 validation samples normalized in `[0.0, 1.0]`."""
        ),
        nbf.v4.new_code_cell(
"""print("Training & Validation Shapes (Test Set Untouched):")
print(f"  DNN Train : {x_train_dnn.shape} | dtype={x_train_dnn.dtype} | range=[{x_train_dnn.min():.1f}, {x_train_dnn.max():.1f}]")
print(f"  DNN Val   : {x_val_dnn.shape}   | dtype={x_val_dnn.dtype}")
print(f"  CNN Train : {x_train_cnn.shape} | dtype={x_train_cnn.dtype} | range=[{x_train_cnn.min():.1f}, {x_train_cnn.max():.1f}]")
print(f"  CNN Val   : {x_val_cnn.shape}   | dtype={x_val_cnn.dtype}")
print(f"  Labels    : y_train={y_train.shape}, y_val={y_val.shape}")"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 5. Set Random Seeds
Fixing random seeds (`seed=42`) ensures weight initialization and batch shuffling are reproducible."""
        ),
        nbf.v4.new_code_cell(
"""SEED = 42
EPOCHS = 20
BATCH_SIZE = 128
set_reproducible_seed(SEED)
print(f"Reproducible seed set to {SEED} | Epochs={EPOCHS} | Batch Size={BATCH_SIZE}")"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 6. Configure Training Callbacks
Our training pipeline (`src/training.py`) configures three callbacks automatically:
- **EarlyStopping** (`monitor='val_loss'`, `patience=5`, `restore_best_weights=True`)
- **ModelCheckpoint** (`monitor='val_loss'`, `save_best_only=True`)
- **ReduceLROnPlateau** (`monitor='val_loss'`, `factor=0.5`, `patience=3`)"""
        ),
        nbf.v4.new_code_cell(
"""dnn_ckpt = os.path.abspath(os.path.join("..", "models", "checkpoints", "dnn_best.keras"))
cnn_ckpt = os.path.abspath(os.path.join("..", "models", "checkpoints", "cnn_best.keras"))
sample_callbacks = create_training_callbacks(dnn_ckpt)
print("Configured callbacks:", [type(cb).__name__ for cb in sample_callbacks])"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 7. Build and Train the DNN
We train `FashionMNIST_DNN` on the flattened `(54000, 784)` training set and validate on `(6000, 784)`."""
        ),
        nbf.v4.new_code_cell(
"""dnn_model, dnn_results = train_dnn(
    x_train=x_train_dnn,
    y_train=y_train,
    x_val=x_val_dnn,
    y_val=y_val,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    seed=SEED,
    checkpoint_path=dnn_ckpt,
    verbose=2,
)"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 8. Display DNN Training History"""
        ),
        nbf.v4.new_code_cell(
"""dnn_hist_df = pd.DataFrame({
    "epoch": range(1, dnn_results["epochs_completed"] + 1),
    **dnn_results["history"],
})
display(dnn_hist_df.tail(10))
print(f"DNN Best Val Accuracy: {dnn_results['best_val_accuracy']*100:.2f}% | Best Val Loss: {dnn_results['best_val_loss']:.4f} (Epoch {dnn_results['best_epoch']})")"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 9. Plot DNN Accuracy and Loss"""
        ),
        nbf.v4.new_code_cell(
"""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
ep_dnn = range(1, dnn_results["epochs_completed"] + 1)

ax1.plot(ep_dnn, dnn_results["history"]["accuracy"], marker="o", label="Train Accuracy")
ax1.plot(ep_dnn, dnn_results["history"]["val_accuracy"], marker="s", label="Val Accuracy")
ax1.set_title("DNN Training vs. Validation Accuracy")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy")
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend()

ax2.plot(ep_dnn, dnn_results["history"]["loss"], marker="o", label="Train Loss")
ax2.plot(ep_dnn, dnn_results["history"]["val_loss"], marker="s", label="Val Loss")
ax2.set_title("DNN Training vs. Validation Loss")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.legend()

plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 10. Build and Train the CNN
Now we train `FashionMNIST_CNN` independently on the 4D `(54000, 28, 28, 1)` training set."""
        ),
        nbf.v4.new_code_cell(
"""cnn_model, cnn_results = train_cnn(
    x_train=x_train_cnn,
    y_train=y_train,
    x_val=x_val_cnn,
    y_val=y_val,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    seed=SEED,
    checkpoint_path=cnn_ckpt,
    verbose=2,
)"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 11. Display CNN Training History"""
        ),
        nbf.v4.new_code_cell(
"""cnn_hist_df = pd.DataFrame({
    "epoch": range(1, cnn_results["epochs_completed"] + 1),
    **cnn_results["history"],
})
display(cnn_hist_df.tail(10))
print(f"CNN Best Val Accuracy: {cnn_results['best_val_accuracy']*100:.2f}% | Best Val Loss: {cnn_results['best_val_loss']:.4f} (Epoch {cnn_results['best_epoch']})")"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 12. Plot CNN Accuracy and Loss"""
        ),
        nbf.v4.new_code_cell(
"""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
ep_cnn = range(1, cnn_results["epochs_completed"] + 1)

ax1.plot(ep_cnn, cnn_results["history"]["accuracy"], marker="o", label="Train Accuracy")
ax1.plot(ep_cnn, cnn_results["history"]["val_accuracy"], marker="s", label="Val Accuracy")
ax1.set_title("CNN Training vs. Validation Accuracy")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy")
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend()

ax2.plot(ep_cnn, cnn_results["history"]["loss"], marker="o", label="Train Loss")
ax2.plot(ep_cnn, cnn_results["history"]["val_loss"], marker="s", label="Val Loss")
ax2.set_title("CNN Training vs. Validation Loss")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.legend()

plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 13. Compare DNN and CNN Validation Performance
(Preliminary validation comparison only — final test-set evaluation happens in Phase 8.)"""
        ),
        nbf.v4.new_code_cell(
"""comparison_df = pd.DataFrame([
    {
        "Model": "DNN",
        "Parameters": dnn_model.count_params(),
        "Epochs Completed": dnn_results["epochs_completed"],
        "Best Val Accuracy (%)": round(dnn_results["best_val_accuracy"] * 100, 2),
        "Best Val Loss": round(dnn_results["best_val_loss"], 4),
        "Duration (s)": round(dnn_results["duration_seconds"], 2),
    },
    {
        "Model": "CNN",
        "Parameters": cnn_model.count_params(),
        "Epochs Completed": cnn_results["epochs_completed"],
        "Best Val Accuracy (%)": round(cnn_results["best_val_accuracy"] * 100, 2),
        "Best Val Loss": round(cnn_results["best_val_loss"], 4),
        "Duration (s)": round(cnn_results["duration_seconds"], 2),
    },
])
display(comparison_df)"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 14. Save Trained Models & Artifacts
Both best checkpoints (`models/checkpoints/`) and final models (`models/dnn_model.keras`, `models/cnn_model.keras`) are saved locally."""
        ),
        nbf.v4.new_code_cell(
"""dnn_final = os.path.abspath(os.path.join("..", "models", "dnn_model.keras"))
cnn_final = os.path.abspath(os.path.join("..", "models", "cnn_model.keras"))
dnn_model.save(dnn_final)
cnn_model.save(cnn_final)

save_training_history_csv(dnn_results["history"], os.path.abspath(os.path.join("..", "reports", "training", "dnn_training_history.csv")))
save_training_history_csv(cnn_results["history"], os.path.abspath(os.path.join("..", "reports", "training", "cnn_training_history.csv")))

print("Saved DNN:", dnn_final)
print("Saved CNN:", cnn_final)"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 15. Final Observations
- Both models trained cleanly on the 54,000 training split and validated on the 6,000 validation split.
- `EarlyStopping` and `ReduceLROnPlateau` prevented runaway overfitting and automatically restored the best validation-loss weights.
- The **10,000-image test set remains completely untouched** and is ready for formal evaluation in **Phase 8**."""
        ),
    ]

    nb["cells"] = cells
    path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "notebooks", "05_model_training.ipynb"))
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Written: {path}")


if __name__ == "__main__":
    create_training_notebook()
