"""
scripts/evaluate_models.py — Full Test-Set Model Evaluation (Phase 8)
=====================================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 8 — Model Evaluation

Evaluates the trained Phase 7 DNN and CNN models on the strictly held-out
10,000-image Fashion-MNIST test set. Generates:
- Classification reports (CSV + Markdown)
- Raw & normalized 10x10 confusion matrices (PNG)
- 5 DNN vs. CNN comparison charts (PNG)
- Misclassified sample grids (12 examples per model, PNG)
- Comprehensive reports/evaluation/EVALUATION_REPORT.md
"""

import os
import sys
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd

from src.evaluation import (
    ORDERED_CLASS_NAMES,
    analyze_and_plot_misclassified,
    build_and_save_classification_report,
    compute_and_plot_confusion_matrices,
    evaluate_keras_model,
    get_environment_info,
    load_test_data,
    load_trained_model,
    plot_comparison_charts,
)


def _format_df_as_markdown(df: pd.DataFrame, total_support: int) -> str:
    """Formats a classification report DataFrame as a clean Markdown table."""
    lines = [
        "| Category | Precision | Recall | F1-Score | Support |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for idx_name, row in df.iterrows():
        sup = int(row["support"]) if idx_name != "accuracy" else total_support
        lines.append(
            f"| {idx_name} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1-score']:.4f} | {sup} |"
        )
    return "\n".join(lines)


def _write_evaluation_report(
    report_path: str,
    env_info: Dict[str, str],
    dnn_ckpt: str,
    cnn_ckpt: str,
    dnn_metrics: Dict[str, Any],
    cnn_metrics: Dict[str, Any],
    dnn_df: pd.DataFrame,
    cnn_df: pd.DataFrame,
    dnn_pairs: List[Tuple[str, str, int]],
    cnn_pairs: List[Tuple[str, str, int]],
    dnn_mis: Dict[str, Any],
    cnn_mis: Dict[str, Any],
) -> None:
    """Writes reports/evaluation/EVALUATION_REPORT.md with all 17 required sections."""
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)

    acc_diff = (cnn_metrics["accuracy"] - dnn_metrics["accuracy"]) * 100.0
    dnn_top_pairs = "\n".join(
        [f"  - True **{t}** predicted as **{p}**: `{c}` times" for t, p, c in dnn_pairs[:5]]
    )
    cnn_top_pairs = "\n".join(
        [f"  - True **{t}** predicted as **{p}**: `{c}` times" for t, p, c in cnn_pairs[:5]]
    )

    dnn_table = _format_df_as_markdown(dnn_df, 10000)
    cnn_table = _format_df_as_markdown(cnn_df, 10000)

    winner = "CNN (`FashionMNIST_CNN`)" if cnn_metrics["accuracy"] > dnn_metrics["accuracy"] else "DNN (`FashionMNIST_DNN`)"

    content = f"""# Phase 8 — Model Evaluation Report (Held-Out Test Set)

> **Important Distinction:** Every metric in this report is measured on the **10,000 held-out test images** that remained untouched throughout Phases 1–7.
> - **Training accuracy** measures fit on the 54,000 training images.
> - **Validation accuracy** guided Phase 7 callbacks on the 6,000 validation images.
> - **Test accuracy** (reported here) measures true generalization to completely unseen data.

---

## 1. Introduction
In Phase 8, we evaluate our two trained Fashion-MNIST models—the baseline Deep Neural Network (`FashionMNIST_DNN`) and the Convolutional Neural Network (`FashionMNIST_CNN`)—on the exact same 10,000-image test dataset without any retraining or hyperparameter tuning.

## 2. Purpose of Model Evaluation
Model evaluation answers three practical questions before moving toward optimization (Phase 9) and web deployment (Phase 10+):
1. How well does each model generalize to unseen clothing images?
2. Which specific clothing categories are easy vs. frequently confused?
3. How fast does each model run inference on CPU?

## 3. Dataset Description
- **Dataset:** Fashion-MNIST Test Split (Zalando Research)
- **Test Samples:** `10,000` grayscale images (`1,000` per class across 10 classes)
- **Resolution & Normalization:** `28 × 28`, normalized to `[0.0, 1.0]` (`float32`), integer labels `0–9` (`int64`)
- **DNN Test Input Shape:** `(10000, 784)`
- **CNN Test Input Shape:** `(10000, 28, 28, 1)`

## 4. Evaluation Methodology
- Loaded best-validation checkpoints saved during Phase 7 (`{dnn_ckpt}` and `{cnn_ckpt}`).
- Verified input shapes, output shapes `(None, 10)`, finite probabilities, and Softmax row sums (`~1.0`).
- Ran `model.evaluate()` for exact test loss and `model.predict()` (with warm-up excluded) for timed inference and Scikit-learn metrics.
- **Averaging Methods Explained:**
  - **Macro average** treats all 10 classes equally (simple mean across classes).
  - **Weighted average** weights each class by its support (`1,000` each here—so macro and weighted averages match closely on balanced Fashion-MNIST).

## 5. DNN Model Description
- **Architecture:** `Input(784) -> Dense(512, ReLU) -> Dropout(0.2) -> Dense(256, ReLU) -> Dropout(0.2) -> Dense(128, ReLU) -> Dense(10, Softmax)`
- **Checkpoint Evaluated:** `{dnn_ckpt}`
- **Phase 7 Reference:** Best Validation Accuracy `89.65%` (`20/20` epochs)

## 6. CNN Model Description
- **Architecture:** `Input(28, 28, 1) -> Conv2D(32, 3x3, ReLU) -> MaxPool(2x2) -> Conv2D(64, 3x3, ReLU) -> MaxPool(2x2) -> Flatten -> Dense(128, ReLU) -> Dropout(0.3) -> Dense(10, Softmax)`
- **Checkpoint Evaluated:** `{cnn_ckpt}`
- **Phase 7 Reference:** Best Validation Accuracy `92.10%` (`19/20` epochs, best weights restored from Epoch 14)

## 7. Evaluation Hardware & Software Configuration
- **OS:** `{env_info['os']}`
- **Python:** `{env_info['python_version']}`
- **TensorFlow:** `{env_info['tensorflow_version']}` | **NumPy:** `{env_info['numpy_version']}`
- **Devices:** `{env_info['cpu_devices']}` CPU, `{env_info['gpu_devices']}` GPU

## 8. DNN Test Metrics
| Metric | Measured Value |
| :--- | :---: |
| **Test Accuracy** | `{dnn_metrics['accuracy'] * 100:.2f}%` |
| **Test Loss** | `{dnn_metrics['test_loss']:.4f}` |
| **Macro Precision** | `{dnn_metrics['precision_macro'] * 100:.2f}%` |
| **Weighted Precision** | `{dnn_metrics['precision_weighted'] * 100:.2f}%` |
| **Macro Recall** | `{dnn_metrics['recall_macro'] * 100:.2f}%` |
| **Weighted Recall** | `{dnn_metrics['recall_weighted'] * 100:.2f}%` |
| **Macro F1-Score** | `{dnn_metrics['f1_macro'] * 100:.2f}%` |
| **Weighted F1-Score** | `{dnn_metrics['f1_weighted'] * 100:.2f}%` |

## 9. CNN Test Metrics
| Metric | Measured Value |
| :--- | :---: |
| **Test Accuracy** | `{cnn_metrics['accuracy'] * 100:.2f}%` |
| **Test Loss** | `{cnn_metrics['test_loss']:.4f}` |
| **Macro Precision** | `{cnn_metrics['precision_macro'] * 100:.2f}%` |
| **Weighted Precision** | `{cnn_metrics['precision_weighted'] * 100:.2f}%` |
| **Macro Recall** | `{cnn_metrics['recall_macro'] * 100:.2f}%` |
| **Weighted Recall** | `{cnn_metrics['recall_weighted'] * 100:.2f}%` |
| **Macro F1-Score** | `{cnn_metrics['f1_macro'] * 100:.2f}%` |
| **Weighted F1-Score** | `{cnn_metrics['f1_weighted'] * 100:.2f}%` |

## 10. Per-Class Classification Reports

### 10.1 DNN Classification Report
{dnn_table}

### 10.2 CNN Classification Report
{cnn_table}

## 11. Confusion Matrix Observations
- **Visualizations:**
  - DNN: [`figures/dnn_confusion_matrix.png`](figures/dnn_confusion_matrix.png) (and normalized [`figures/dnn_confusion_matrix_normalized.png`](figures/dnn_confusion_matrix_normalized.png))
  - CNN: [`figures/cnn_confusion_matrix.png`](figures/cnn_confusion_matrix.png) (and normalized [`figures/cnn_confusion_matrix_normalized.png`](figures/cnn_confusion_matrix_normalized.png))
- **How to Read:** Diagonal cells show correct predictions; off-diagonal cells show confusions where a garment from the row's true class was predicted as the column's class.
- **Top DNN Confused Pairs:**
{dnn_top_pairs}
- **Top CNN Confused Pairs:**
{cnn_top_pairs}

## 12. Misclassified Image Analysis
- **Visualizations:** [`figures/dnn_misclassified.png`](figures/dnn_misclassified.png) & [`figures/cnn_misclassified.png`](figures/cnn_misclassified.png)
- **Mistake Breakdown (Confident Mistakes `>= 70%` vs. Uncertain Predictions `< 70%`):**
  - **DNN:** `{dnn_mis['total_misclassified']:,}` total errors (`{dnn_mis['confident_mistakes_ge_70pct']:,}` high-confidence mistakes, `{dnn_mis['uncertain_mistakes_lt_70pct']:,}` uncertain predictions; mean error confidence `{dnn_mis['mean_error_confidence'] * 100:.2f}%`).
  - **CNN:** `{cnn_mis['total_misclassified']:,}` total errors (`{cnn_mis['confident_mistakes_ge_70pct']:,}` high-confidence mistakes, `{cnn_mis['uncertain_mistakes_lt_70pct']:,}` uncertain predictions; mean error confidence `{cnn_mis['mean_error_confidence'] * 100:.2f}%`).
- **Why Confusion Occurs:** At `28 × 28` grayscale resolution, **Shirt**, **T-shirt/top**, **Pullover**, and **Coat** share nearly identical outer silhouettes; fine button or collar cues are sometimes blurred.

## 13. Inference-Time Comparison (10,000 Test Images, Warm-Up Excluded)
| Metric | DNN | CNN |
| :--- | :---: | :---: |
| **Total Inference Time** | `{dnn_metrics['total_seconds']:.3f}s` | `{cnn_metrics['total_seconds']:.3f}s` |
| **Average Time per Image** | `{dnn_metrics['avg_ms_per_image']:.4f} ms` | `{cnn_metrics['avg_ms_per_image']:.4f} ms` |
| **Throughput (Images / sec)** | `{dnn_metrics['images_per_second']:,.1f}` | `{cnn_metrics['images_per_second']:,.1f}` |

## 14. DNN vs. CNN Overall Comparison
- **Comparison Charts:**
  - [`figures/dnn_vs_cnn_accuracy.png`](figures/dnn_vs_cnn_accuracy.png)
  - [`figures/dnn_vs_cnn_precision.png`](figures/dnn_vs_cnn_precision.png)
  - [`figures/dnn_vs_cnn_recall.png`](figures/dnn_vs_cnn_recall.png)
  - [`figures/dnn_vs_cnn_f1.png`](figures/dnn_vs_cnn_f1.png)
  - [`figures/dnn_vs_cnn_inference_time.png`](figures/dnn_vs_cnn_inference_time.png)
- **Summary:** {winner} leads in test accuracy by `{abs(acc_diff):.2f}%` (`{cnn_metrics['accuracy'] * 100:.2f}%` CNN vs. `{dnn_metrics['accuracy'] * 100:.2f}%` DNN) while using `342,400` fewer trainable parameters.

## 15. Strengths and Weaknesses
- **DNN Strengths:** Extremely fast CPU inference (`{dnn_metrics['avg_ms_per_image']:.4f} ms/image`) and strong performance on distinct silhouettes like **Trouser** and **Bag**.
- **DNN Weaknesses:** Flattening destroys 2D spatial neighborhoods, leading to higher error rates on upper-body apparel (**Shirt**).
- **CNN Strengths:** Preserves 2D geometry with shared 3×3 filters, delivering higher test accuracy and lower test loss with fewer parameters.
- **CNN Weaknesses:** Slightly slower CPU inference than the flat DNN due to convolution operations, and still shows residual confusion between **Shirt** and **T-shirt/top** / **Pullover**.

## 16. Limitations
- Neither model is perfect (`100%` accuracy is unrealistic on `28 × 28` grayscale thumbnails where even human labelers sometimes confuse shirts and tops).
- Models were evaluated on clean, centered Fashion-MNIST images; real-world user photos (Phase 10) will require careful resizing, grayscale conversion, and background handling.

## 17. Final Conclusion
On the untouched 10,000-image Fashion-MNIST test set, **{winner}** outperformed the baseline across accuracy (`{cnn_metrics['accuracy'] * 100:.2f}%` vs. `{dnn_metrics['accuracy'] * 100:.2f}%`), test loss (`{cnn_metrics['test_loss']:.4f}` vs. `{dnn_metrics['test_loss']:.4f}`), macro F1 (`{cnn_metrics['f1_macro'] * 100:.2f}%` vs. `{dnn_metrics['f1_macro'] * 100:.2f}%`), and parameter efficiency. In **Phase 9 (Model Optimization)**, we can target the remaining upper-body confusion using Batch Normalization, tuning, and data augmentation.
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content)


def main() -> None:
    print("\n" + "=" * 65)
    print("  PHASE 8: MODEL EVALUATION ON HELD-OUT TEST SET (10,000 IMAGES)")
    print("=" * 65 + "\n")

    env_info = get_environment_info()
    x_test_dnn, x_test_cnn, y_test = load_test_data()

    dnn_model, dnn_ckpt = load_trained_model(
        preferred_path=os.path.join("models", "checkpoints", "dnn_best.keras"),
        fallback_path=os.path.join("models", "dnn_model.keras"),
        expected_input_shape=(784,),
    )
    cnn_model, cnn_ckpt = load_trained_model(
        preferred_path=os.path.join("models", "checkpoints", "cnn_best.keras"),
        fallback_path=os.path.join("models", "cnn_model.keras"),
        expected_input_shape=(28, 28, 1),
    )

    # Evaluate DNN
    dnn_probs, dnn_preds, dnn_metrics = evaluate_keras_model(dnn_model, x_test_dnn, y_test)
    dnn_df = build_and_save_classification_report(
        y_test,
        dnn_preds,
        csv_path=os.path.join("reports", "evaluation", "dnn_classification_report.csv"),
        md_path=os.path.join("reports", "evaluation", "dnn_classification_report.md"),
        model_title="DNN (FashionMNIST_DNN)",
    )
    _, dnn_pairs = compute_and_plot_confusion_matrices(
        y_test,
        dnn_preds,
        "DNN (FashionMNIST_DNN)",
        raw_cm_path=os.path.join("reports", "evaluation", "figures", "dnn_confusion_matrix.png"),
        norm_cm_path=os.path.join("reports", "evaluation", "figures", "dnn_confusion_matrix_normalized.png"),
    )

    # Evaluate CNN
    cnn_probs, cnn_preds, cnn_metrics = evaluate_keras_model(cnn_model, x_test_cnn, y_test)
    cnn_df = build_and_save_classification_report(
        y_test,
        cnn_preds,
        csv_path=os.path.join("reports", "evaluation", "cnn_classification_report.csv"),
        md_path=os.path.join("reports", "evaluation", "cnn_classification_report.md"),
        model_title="CNN (FashionMNIST_CNN)",
    )
    _, cnn_pairs = compute_and_plot_confusion_matrices(
        y_test,
        cnn_preds,
        "CNN (FashionMNIST_CNN)",
        raw_cm_path=os.path.join("reports", "evaluation", "figures", "cnn_confusion_matrix.png"),
        norm_cm_path=os.path.join("reports", "evaluation", "figures", "cnn_confusion_matrix_normalized.png"),
    )

    # Comparison charts
    plot_comparison_charts(
        dnn_metrics,
        cnn_metrics,
        figures_dir=os.path.join("reports", "evaluation", "figures"),
    )

    # Misclassified analysis (using unmodified 28x28 view of x_test_cnn)
    x_test_2d = x_test_cnn[:, :, :, 0]
    dnn_mis = analyze_and_plot_misclassified(
        x_test_2d,
        y_test,
        dnn_probs,
        dnn_preds,
        "DNN (FashionMNIST_DNN)",
        os.path.join("reports", "evaluation", "figures", "dnn_misclassified.png"),
        num_examples=12,
    )
    cnn_mis = analyze_and_plot_misclassified(
        x_test_2d,
        y_test,
        cnn_probs,
        cnn_preds,
        "CNN (FashionMNIST_CNN)",
        os.path.join("reports", "evaluation", "figures", "cnn_misclassified.png"),
        num_examples=12,
    )

    _write_evaluation_report(
        os.path.join("reports", "evaluation", "EVALUATION_REPORT.md"),
        env_info,
        dnn_ckpt,
        cnn_ckpt,
        dnn_metrics,
        cnn_metrics,
        dnn_df,
        cnn_df,
        dnn_pairs,
        cnn_pairs,
        dnn_mis,
        cnn_mis,
    )

    print("\n" + "=" * 65)
    print("  TEST EVALUATION SUMMARY (10,000 UNSEEN IMAGES)")
    print("=" * 65)
    print(f"  DNN | Test Acc: {dnn_metrics['accuracy']*100:.2f}% | Test Loss: {dnn_metrics['test_loss']:.4f} | Macro F1: {dnn_metrics['f1_macro']*100:.2f}% | Time: {dnn_metrics['total_seconds']:.3f}s")
    print(f"  CNN | Test Acc: {cnn_metrics['accuracy']*100:.2f}% | Test Loss: {cnn_metrics['test_loss']:.4f} | Macro F1: {cnn_metrics['f1_macro']*100:.2f}% | Time: {cnn_metrics['total_seconds']:.3f}s")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
