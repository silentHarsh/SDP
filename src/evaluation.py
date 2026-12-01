"""
src/evaluation.py — Model Evaluation Module (Phase 8)
===================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 8 — Model Evaluation

Provides clean, modular, reusable functions for evaluating trained DNN and CNN
models on the strictly held-out 10,000-image Fashion-MNIST test set.

CRITICAL RULES:
- Never retrain or fine-tune models in this module.
- Never modify test images or test labels.
- Always prefer verified best-validation checkpoints when available.
"""

import os
import sys
import time
import platform
import logging
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.data_loader import LABEL_NAMES
from src.preprocessing import load_processed_data, validate_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ORDERED_CLASS_NAMES: List[str] = [LABEL_NAMES[i] for i in range(10)]


def get_environment_info() -> Dict[str, str]:
    """Captures hardware/software environment details for reproducible reporting."""
    cpus = tf.config.list_physical_devices("CPU")
    gpus = tf.config.list_physical_devices("GPU")
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": platform.python_version(),
        "tensorflow_version": tf.__version__,
        "numpy_version": np.__version__,
        "cpu_devices": str(len(cpus)),
        "gpu_devices": str(len(gpus)),
    }


def load_trained_model(
    preferred_path: str,
    fallback_path: Optional[str],
    expected_input_shape: Tuple[int, ...],
    expected_num_classes: int = 10,
) -> Tuple[tf.keras.Model, str]:
    """
    Loads a saved Keras model, preferring the best-validation checkpoint.
    Validates input shape, output shape, finite probabilities, and probability sums.

    Raises:
        FileNotFoundError: If neither preferred_path nor fallback_path exists.
        ValueError: If model shapes or probability outputs fail validation.
    """
    chosen_path = None
    if preferred_path and os.path.exists(preferred_path):
        chosen_path = preferred_path
    elif fallback_path and os.path.exists(fallback_path):
        chosen_path = fallback_path
    else:
        raise FileNotFoundError(
            f"Trained model file not found. Checked preferred='{preferred_path}' "
            f"and fallback='{fallback_path}'. Run Phase 7 training first."
        )

    logger.info("Loading trained model from: %s", chosen_path)
    model = tf.keras.models.load_model(chosen_path)

    actual_in = tuple(model.input_shape[1:])
    actual_out = tuple(model.output_shape[1:])
    if actual_in != expected_input_shape:
        raise ValueError(f"Expected model input shape {expected_input_shape}, got {actual_in}.")
    if actual_out != (expected_num_classes,):
        raise ValueError(f"Expected model output shape ({expected_num_classes},), got {actual_out}.")

    # Quick synthetic sanity check
    dummy = np.zeros((2, *expected_input_shape), dtype=np.float32)
    probs = model.predict(dummy, verbose=0)
    if not np.all(np.isfinite(probs)):
        raise ValueError(f"Model '{chosen_path}' produced non-finite probabilities.")
    row_sums = np.sum(probs, axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-4):
        raise ValueError(f"Model '{chosen_path}' probabilities do not sum to 1.0: {row_sums}")

    logger.info("Verified model %s | input=%s | output=%s | prob_sum=%.6f",
                model.name, actual_in, actual_out, float(row_sums[0]))
    return model, chosen_path


def load_test_data(
    processed_path: str = "data/processed/fashion_mnist_processed.npz",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Loads ONLY the held-out 10,000-image test split from the Phase 5 archive.
    Training and validation splits are intentionally excluded.
    """
    data = load_processed_data(processed_path)
    x_test_dnn = data["x_test_dnn"]
    x_test_cnn = data["x_test_cnn"]
    y_test = data["y_test"]

    validate_dataset(x_test_dnn, y_test, expected_count=10000, dataset_name="Test DNN", is_normalized=True)
    validate_dataset(x_test_cnn, y_test, expected_count=10000, dataset_name="Test CNN", is_normalized=True)

    return x_test_dnn, x_test_cnn, y_test


def predict_with_timing(
    model: tf.keras.Model,
    x_test: np.ndarray,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Generates class probabilities and predicted labels while accurately measuring
    inference time (excluding initial TensorFlow graph warm-up).

    Returns:
        (y_pred_probs, y_pred_classes, timing_dict)
    """
    if len(x_test) == 0:
        raise ValueError("x_test cannot be empty.")

    # Warm-up pass (excluded from timed inference)
    warmup_n = min(32, len(x_test))
    _ = model.predict(x_test[:warmup_n], batch_size=warmup_n, verbose=0)

    start_time = time.perf_counter()
    y_pred_probs = model.predict(x_test, batch_size=batch_size, verbose=0)
    total_seconds = time.perf_counter() - start_time

    if not np.all(np.isfinite(y_pred_probs)):
        raise ValueError("Predictions contain NaN or Inf values.")

    row_sums = np.sum(y_pred_probs, axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-4):
        raise ValueError("Predicted probability rows do not sum to 1.0.")

    y_pred_classes = np.argmax(y_pred_probs, axis=1).astype(np.int64)
    n_samples = len(x_test)

    timing_dict = {
        "total_seconds": float(total_seconds),
        "avg_ms_per_image": float((total_seconds / n_samples) * 1000.0),
        "images_per_second": float(n_samples / total_seconds) if total_seconds > 0 else 0.0,
    }
    return y_pred_probs, y_pred_classes, timing_dict


def calculate_evaluation_metrics(
    y_true: np.ndarray,
    y_pred_classes: np.ndarray,
    timing_dict: Optional[Dict[str, float]] = None,
    test_loss: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Computes accuracy, macro/weighted precision, recall, F1-score, optional test loss,
    and merges inference timing metrics.
    """
    if len(y_true) != len(y_pred_classes):
        raise ValueError(f"Mismatched lengths: y_true ({len(y_true)}) vs y_pred ({len(y_pred_classes)}).")
    if len(y_true) == 0:
        raise ValueError("y_true cannot be empty.")

    acc = float(accuracy_score(y_true, y_pred_classes))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred_classes, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred_classes, average="weighted", zero_division=0
    )

    metrics: Dict[str, Any] = {
        "accuracy": acc,
        "precision_macro": float(p_macro),
        "precision_weighted": float(p_weighted),
        "recall_macro": float(r_macro),
        "recall_weighted": float(r_weighted),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "test_loss": float(test_loss) if test_loss is not None else None,
    }
    if timing_dict:
        metrics.update(timing_dict)
    return metrics


def evaluate_keras_model(
    model: tf.keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Full evaluation helper: computes test loss via model.evaluate(), runs timed
    prediction, and calculates all classification metrics.
    """
    eval_res = model.evaluate(x_test, y_test, batch_size=batch_size, verbose=0)
    test_loss = float(eval_res[0]) if isinstance(eval_res, (list, tuple)) else float(eval_res)

    y_pred_probs, y_pred_classes, timing_dict = predict_with_timing(model, x_test, batch_size=batch_size)
    metrics = calculate_evaluation_metrics(
        y_true=y_test,
        y_pred_classes=y_pred_classes,
        timing_dict=timing_dict,
        test_loss=test_loss,
    )
    return y_pred_probs, y_pred_classes, metrics


def build_and_save_classification_report(
    y_true: np.ndarray,
    y_pred_classes: np.ndarray,
    csv_path: str,
    md_path: Optional[str] = None,
    model_title: str = "Model",
    class_names: List[str] = ORDERED_CLASS_NAMES,
) -> pd.DataFrame:
    """
    Generates per-class precision, recall, F1-score, and support, saving to CSV
    and optionally to a readable Markdown file.
    """
    report_dict = classification_report(
        y_true,
        y_pred_classes,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    df = pd.DataFrame(report_dict).transpose()
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    df.to_csv(csv_path, index_label="class_or_avg")

    if md_path:
        os.makedirs(os.path.dirname(os.path.abspath(md_path)), exist_ok=True)
        lines = [
            f"# {model_title} — Test Classification Report (Phase 8)",
            "",
            "| Category | Precision | Recall | F1-Score | Support |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for idx_name, row in df.iterrows():
            lines.append(
                f"| {idx_name} | {row['precision']:.4f} | {row['recall']:.4f} | "
                f"{row['f1-score']:.4f} | {int(row['support']) if idx_name != 'accuracy' else len(y_true)} |"
            )
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    logger.info("Saved %s classification report to: %s", model_title, csv_path)
    return df


def compute_and_plot_confusion_matrices(
    y_true: np.ndarray,
    y_pred_classes: np.ndarray,
    model_title: str,
    raw_cm_path: str,
    norm_cm_path: Optional[str] = None,
    class_names: List[str] = ORDERED_CLASS_NAMES,
) -> Tuple[np.ndarray, List[Tuple[str, str, int]]]:
    """
    Computes the 10x10 confusion matrix, saves annotated Seaborn heatmaps
    (raw counts and optional row-normalized percentages), and returns the
    top off-diagonal confused class pairs.
    """
    cm = confusion_matrix(y_true, y_pred_classes, labels=list(range(len(class_names))))
    os.makedirs(os.path.dirname(os.path.abspath(raw_cm_path)), exist_ok=True)

    # Raw counts heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title(f"{model_title} — Test Confusion Matrix (Counts)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Category", fontsize=11, fontweight="bold")
    ax.set_ylabel("Actual (True) Category", fontsize=11, fontweight="bold")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(raw_cm_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    if norm_cm_path:
        os.makedirs(os.path.dirname(os.path.abspath(norm_cm_path)), exist_ok=True)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums != 0)
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm_norm * 100.0,
            annot=True,
            fmt=".1f",
            cmap="YlGnBu",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_title(f"{model_title} — Normalized Confusion Matrix (% per True Class)", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Predicted Category", fontsize=11, fontweight="bold")
        ax.set_ylabel("Actual (True) Category", fontsize=11, fontweight="bold")
        plt.xticks(rotation=35, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        fig.savefig(norm_cm_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Extract top off-diagonal confused pairs
    confused_pairs: List[Tuple[str, str, int]] = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                confused_pairs.append((class_names[i], class_names[j], int(cm[i, j])))
    confused_pairs.sort(key=lambda x: x[2], reverse=True)

    return cm, confused_pairs


def plot_comparison_charts(
    dnn_metrics: Dict[str, Any],
    cnn_metrics: Dict[str, Any],
    figures_dir: str,
) -> List[str]:
    """
    Generates all 5 DNN vs CNN comparison bar charts in figures_dir:
    1. Accuracy
    2. Precision (Macro & Weighted)
    3. Recall (Macro & Weighted)
    4. F1-Score (Macro & Weighted)
    5. Inference Time (ms/image & images/sec)
    """
    os.makedirs(figures_dir, exist_ok=True)
    saved_paths: List[str] = []

    def _bar_pair(title: str, ylabel: str, labels: List[str], dnn_vals: List[float], cnn_vals: List[float], filename: str, fmt: str = ".2f"):
        fig, ax = plt.subplots(figsize=(7.5, 5))
        x = np.arange(len(labels))
        width = 0.34
        b1 = ax.bar(x - width / 2, dnn_vals, width, label="DNN", color="#3498db")
        b2 = ax.bar(x + width / 2, cnn_vals, width, label="CNN", color="#2ecc71")
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        max_v = max(max(dnn_vals), max(cnn_vals))
        ax.set_ylim(0, max_v * 1.18 if max_v > 0 else 1.0)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(loc="best")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + max_v * 0.02, f"{h:{fmt}}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        out_path = os.path.join(figures_dir, filename)
        plt.tight_layout()
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)

    _bar_pair(
        "DNN vs. CNN — Test Accuracy Comparison",
        "Accuracy (%)",
        ["Test Accuracy"],
        [dnn_metrics["accuracy"] * 100],
        [cnn_metrics["accuracy"] * 100],
        "dnn_vs_cnn_accuracy.png",
    )
    _bar_pair(
        "DNN vs. CNN — Precision Comparison",
        "Precision (%)",
        ["Macro Precision", "Weighted Precision"],
        [dnn_metrics["precision_macro"] * 100, dnn_metrics["precision_weighted"] * 100],
        [cnn_metrics["precision_macro"] * 100, cnn_metrics["precision_weighted"] * 100],
        "dnn_vs_cnn_precision.png",
    )
    _bar_pair(
        "DNN vs. CNN — Recall Comparison",
        "Recall (%)",
        ["Macro Recall", "Weighted Recall"],
        [dnn_metrics["recall_macro"] * 100, dnn_metrics["recall_weighted"] * 100],
        [cnn_metrics["recall_macro"] * 100, cnn_metrics["recall_weighted"] * 100],
        "dnn_vs_cnn_recall.png",
    )
    _bar_pair(
        "DNN vs. CNN — F1-Score Comparison",
        "F1-Score (%)",
        ["Macro F1-Score", "Weighted F1-Score"],
        [dnn_metrics["f1_macro"] * 100, dnn_metrics["f1_weighted"] * 100],
        [cnn_metrics["f1_macro"] * 100, cnn_metrics["f1_weighted"] * 100],
        "dnn_vs_cnn_f1.png",
    )
    _bar_pair(
        "DNN vs. CNN — Inference Time Comparison",
        "Total Test Inference Time (seconds)",
        ["10,000 Images Inference Time (s)"],
        [dnn_metrics["total_seconds"]],
        [cnn_metrics["total_seconds"]],
        "dnn_vs_cnn_inference_time.png",
        fmt=".3f",
    )

    return saved_paths


def analyze_and_plot_misclassified(
    x_test_2d: np.ndarray,
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    y_pred_classes: np.ndarray,
    model_title: str,
    output_path: str,
    num_examples: int = 12,
    class_names: List[str] = ORDERED_CLASS_NAMES,
) -> Dict[str, Any]:
    """
    Identifies misclassified test samples, distinguishes confident mistakes
    (confidence >= 70%) from uncertain errors (< 70%), and saves a visual grid.
    """
    mis_idx = np.where(y_pred_classes != y_true)[0]
    confidences = np.max(y_pred_probs, axis=1)
    mis_confs = confidences[mis_idx]

    confident_mistakes = int(np.sum(mis_confs >= 0.70))
    uncertain_mistakes = int(np.sum(mis_confs < 0.70))

    n_show = min(num_examples, len(mis_idx))
    if n_show > 0:
        cols = 4
        rows = int(np.ceil(n_show / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(12, 3.2 * rows))
        fig.suptitle(f"{model_title} — Misclassified Test Samples ({n_show} Examples)", fontsize=14, fontweight="bold", y=0.98)
        axes_flat = np.array(axes).reshape(-1)
        for k, ax in enumerate(axes_flat):
            if k < n_show:
                idx = mis_idx[k]
                img = x_test_2d[idx]
                true_lbl = class_names[int(y_true[idx])]
                pred_lbl = class_names[int(y_pred_classes[idx])]
                conf = float(confidences[idx]) * 100.0
                ax.imshow(img, cmap="gray", interpolation="nearest")
                ax.set_title(f"True: {true_lbl}\nPred: {pred_lbl} ({conf:.1f}%)", fontsize=9.5, color="#c0392b")
            ax.axis("off")

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    return {
        "total_misclassified": int(len(mis_idx)),
        "confident_mistakes_ge_70pct": confident_mistakes,
        "uncertain_mistakes_lt_70pct": uncertain_mistakes,
        "mean_error_confidence": float(np.mean(mis_confs)) if len(mis_confs) > 0 else 0.0,
    }
