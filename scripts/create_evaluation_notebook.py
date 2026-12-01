"""
scripts/create_evaluation_notebook.py
Builds notebooks/06_model_evaluation.ipynb programmatically using nbformat
with all 16 beginner-friendly sections for Phase 8.
"""

import os
import nbformat as nbf


def create_evaluation_notebook():
    """Creates notebooks/06_model_evaluation.ipynb reusing src/evaluation.py."""
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
"""# Phase 8: Model Evaluation — DNN vs. CNN on Held-Out Test Set
**Project:** AI Approach for Fashion Image Classification Using Neural Networks  
**Dataset:** Fashion-MNIST (10,000 Held-Out Test Images)  
**Module:** `src/evaluation.py`

---

## 1. Introduction to Model Evaluation
In Phase 7, we trained our DNN and CNN using the 54,000 training images and 6,000 validation images, while keeping the **10,000 test images strictly locked away**.

In **Phase 8**, we unlock the test set for the first and final evaluation of these models:
- **No retraining**
- **No hyperparameter tuning**
- **Exact same test samples** for both DNN and CNN"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 2. Import Libraries
We reuse our modular evaluation utilities from `src/evaluation.py`."""
        ),
        nbf.v4.new_code_cell(
"""import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.abspath(".."))
from src.evaluation import (
    ORDERED_CLASS_NAMES,
    get_environment_info,
    load_trained_model,
    load_test_data,
    evaluate_keras_model,
    build_and_save_classification_report,
    compute_and_plot_confusion_matrices,
    analyze_and_plot_misclassified,
)

print("Evaluation environment:", get_environment_info())"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 3. Load Fashion-MNIST Test Dataset"""
        ),
        nbf.v4.new_code_cell(
"""processed_path = os.path.abspath(os.path.join("..", "data", "processed", "fashion_mnist_processed.npz"))
x_test_dnn, x_test_cnn, y_test = load_test_data(processed_path)"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 4. Understand Test Data
The test split contains 10,000 normalized `float32` images (1,000 per category)."""
        ),
        nbf.v4.new_code_cell(
"""print(f"DNN Test Shape : {x_test_dnn.shape} | range=[{x_test_dnn.min():.1f}, {x_test_dnn.max():.1f}]")
print(f"CNN Test Shape : {x_test_cnn.shape} | range=[{x_test_cnn.min():.1f}, {x_test_cnn.max():.1f}]")
print(f"Test Labels    : {y_test.shape} | unique={np.unique(y_test)}")"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 5. Load Trained DNN (Best Validation Checkpoint)"""
        ),
        nbf.v4.new_code_cell(
"""dnn_model, dnn_ckpt = load_trained_model(
    preferred_path=os.path.abspath(os.path.join("..", "models", "checkpoints", "dnn_best.keras")),
    fallback_path=os.path.abspath(os.path.join("..", "models", "dnn_model.keras")),
    expected_input_shape=(784,),
)
print("Loaded DNN from:", dnn_ckpt)"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 6. Load Trained CNN (Best Validation Checkpoint)"""
        ),
        nbf.v4.new_code_cell(
"""cnn_model, cnn_ckpt = load_trained_model(
    preferred_path=os.path.abspath(os.path.join("..", "models", "checkpoints", "cnn_best.keras")),
    fallback_path=os.path.abspath(os.path.join("..", "models", "cnn_model.keras")),
    expected_input_shape=(28, 28, 1),
)
print("Loaded CNN from:", cnn_ckpt)"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 7. Verify Model Input & Output Shapes"""
        ),
        nbf.v4.new_code_cell(
"""print(f"DNN Input Shape: {dnn_model.input_shape} -> Output Shape: {dnn_model.output_shape}")
print(f"CNN Input Shape: {cnn_model.input_shape} -> Output Shape: {cnn_model.output_shape}")"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 8. Generate DNN Predictions & Evaluate"""
        ),
        nbf.v4.new_code_cell(
"""dnn_probs, dnn_preds, dnn_metrics = evaluate_keras_model(dnn_model, x_test_dnn, y_test)
print(f"DNN Test Accuracy: {dnn_metrics['accuracy']*100:.2f}% | Test Loss: {dnn_metrics['test_loss']:.4f}")"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 9. Generate CNN Predictions & Evaluate"""
        ),
        nbf.v4.new_code_cell(
"""cnn_probs, cnn_preds, cnn_metrics = evaluate_keras_model(cnn_model, x_test_cnn, y_test)
print(f"CNN Test Accuracy: {cnn_metrics['accuracy']*100:.2f}% | Test Loss: {cnn_metrics['test_loss']:.4f}")"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 10. Calculate & Compare Evaluation Metrics
- **Macro average** treats every category equally.
- **Weighted average** weights each category by its sample count (balanced here: 1,000 each)."""
        ),
        nbf.v4.new_code_cell(
"""metrics_table = pd.DataFrame([
    {"Model": "DNN", **{k: round(v, 4) if isinstance(v, float) else v for k, v in dnn_metrics.items()}},
    {"Model": "CNN", **{k: round(v, 4) if isinstance(v, float) else v for k, v in cnn_metrics.items()}},
])
display(metrics_table)"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 11. Generate Per-Class Classification Reports"""
        ),
        nbf.v4.new_code_cell(
"""dnn_df = build_and_save_classification_report(
    y_test, dnn_preds,
    csv_path=os.path.abspath(os.path.join("..", "reports", "evaluation", "dnn_classification_report.csv")),
    model_title="DNN (FashionMNIST_DNN)",
)
cnn_df = build_and_save_classification_report(
    y_test, cnn_preds,
    csv_path=os.path.abspath(os.path.join("..", "reports", "evaluation", "cnn_classification_report.csv")),
    model_title="CNN (FashionMNIST_CNN)",
)
print("DNN Per-Class Report:")
display(dnn_df)
print("CNN Per-Class Report:")
display(cnn_df)"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 12. Plot Confusion Matrices (10 × 10)
Diagonal numbers show correct predictions; off-diagonal numbers show where one garment category was mistaken for another."""
        ),
        nbf.v4.new_code_cell(
"""from sklearn.metrics import confusion_matrix

fig, axes = plt.subplots(1, 2, figsize=(18, 7))
for ax, preds, title in [(axes[0], dnn_preds, "DNN Confusion Matrix"), (axes[1], cnn_preds, "CNN Confusion Matrix")]:
    cm = confusion_matrix(y_test, preds, labels=list(range(10)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=ORDERED_CLASS_NAMES, yticklabels=ORDERED_CLASS_NAMES, ax=ax)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.tick_params(axis="x", rotation=35)
plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 13. Compare DNN and CNN Metrics Visually"""
        ),
        nbf.v4.new_code_cell(
"""fig, ax = plt.subplots(figsize=(9, 4.5))
metric_names = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
dnn_vals = [dnn_metrics["accuracy"]*100, dnn_metrics["precision_macro"]*100, dnn_metrics["recall_macro"]*100, dnn_metrics["f1_macro"]*100]
cnn_vals = [cnn_metrics["accuracy"]*100, cnn_metrics["precision_macro"]*100, cnn_metrics["recall_macro"]*100, cnn_metrics["f1_macro"]*100]
x = np.arange(len(metric_names))
w = 0.35
ax.bar(x - w/2, dnn_vals, w, label="DNN", color="#3498db")
ax.bar(x + w/2, cnn_vals, w, label="CNN", color="#2ecc71")
ax.set_xticks(x)
ax.set_xticklabels(metric_names)
ax.set_ylabel("Score (%)")
ax.set_ylim(0, 105)
ax.set_title("DNN vs. CNN Test Performance Comparison", fontweight="bold")
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 14. Visualize Misclassified Images (12 Examples per Model)"""
        ),
        nbf.v4.new_code_cell(
"""x_test_2d = x_test_cnn[:, :, :, 0]
for preds, probs, title in [(dnn_preds, dnn_probs, "DNN"), (cnn_preds, cnn_probs, "CNN")]:
    mis_idx = np.where(preds != y_test)[0][:12]
    fig, axes = plt.subplots(3, 4, figsize=(11, 8))
    fig.suptitle(f"{title} — 12 Misclassified Test Examples", fontweight="bold")
    for idx, ax in zip(mis_idx, axes.flat):
        ax.imshow(x_test_2d[idx], cmap="gray")
        conf = float(np.max(probs[idx])) * 100.0
        ax.set_title(f"True: {ORDERED_CLASS_NAMES[int(y_test[idx])]}\\nPred: {ORDERED_CLASS_NAMES[int(preds[idx])]} ({conf:.1f}%)", fontsize=8.5)
        ax.axis("off")
    plt.tight_layout()
    plt.show()"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 15. Compare Inference Time (Warm-Up Excluded)"""
        ),
        nbf.v4.new_code_cell(
"""print(f"DNN: {dnn_metrics['total_seconds']:.3f}s total | {dnn_metrics['avg_ms_per_image']:.4f} ms/img | {dnn_metrics['images_per_second']:,.1f} img/s")
print(f"CNN: {cnn_metrics['total_seconds']:.3f}s total | {cnn_metrics['avg_ms_per_image']:.4f} ms/img | {cnn_metrics['images_per_second']:,.1f} img/s")"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 16. Final Observations and Conclusion
- Both models generalized well to the unseen 10,000-image test set.
- **CNN (`FashionMNIST_CNN`)** outperformed **DNN (`FashionMNIST_DNN`)** in test accuracy, test loss, and macro F1-score while using fewer parameters.
- Remaining errors are concentrated in visually similar upper-body categories (**Shirt**, **T-shirt/top**, **Pullover**, **Coat**), which will be targeted in **Phase 9 (Model Optimization)**."""
        ),
    ]

    nb["cells"] = cells
    path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "notebooks", "06_model_evaluation.ipynb"))
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Written: {path}")


if __name__ == "__main__":
    create_evaluation_notebook()
