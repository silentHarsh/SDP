"""
src/optimization.py — Controlled CNN Optimization Pipeline (Phase 9)
==================================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 9 — Model Optimization

Manages controlled hyperparameter and architecture experiments for the
optimized CNN on Fashion-MNIST.

CRITICAL METHODOLOGY RULE:
    This module trains ONLY on the 54,000 training images and evaluates ONLY
    on the 6,000 validation images. The 10,000 held-out test images must NEVER
    be loaded, passed, or used for model selection in Phase 9.
"""

import os
import sys
import json
import time
import shutil
import logging
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from src.model_cnn_optimized import (
    build_optimized_cnn_model,
    validate_optimized_cnn_config,
    verify_optimized_cnn_forward_pass,
)
from src.training import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_SEED,
    create_training_callbacks,
    save_training_history_csv,
    set_reproducible_seed,
    validate_training_config,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Verified Phase 7 baseline CNN metrics (from reports/training/cnn_training_report.md)
BASELINE_CNN_METRICS: Dict[str, Any] = {
    "name": "phase6_baseline_cnn",
    "architecture": "Phase 6 CNN (Conv32 -> MaxPool -> Conv64 -> MaxPool -> Dense128 -> Dropout0.3)",
    "trainable_params": 225034,
    "epochs_completed": 19,
    "best_epoch": 14,
    "best_val_accuracy": 0.9210,
    "best_val_loss": 0.2284,
    "final_train_accuracy": 0.9585,
    "final_train_loss": 0.1144,
    "duration_seconds": 438.04,
}


@dataclass
class OptimizationCandidate:
    """Configuration for a single controlled CNN optimization experiment."""

    name: str
    description: str
    use_batch_norm: bool = True
    dense_dropout_rate: float = 0.3
    conv_dropout_rate: float = 0.0
    use_augmentation: bool = False
    rotation_factor: float = 0.03
    translation_factor: float = 0.05
    optimizer_name: str = "adam"
    learning_rate: float = 0.001

    def validate(self) -> None:
        """Validates candidate configuration values."""
        if not self.name or not self.name.strip():
            raise ValueError("Candidate name must be a non-empty string.")
        validate_optimized_cnn_config(
            input_shape=(28, 28, 1),
            num_classes=10,
            learning_rate=self.learning_rate,
            dense_dropout_rate=self.dense_dropout_rate,
            conv_dropout_rate=self.conv_dropout_rate,
            optimizer_name=self.optimizer_name,
        )


def get_default_candidates() -> List[OptimizationCandidate]:
    """
    Returns a controlled set of 6 CNN optimization candidates covering:
    - Batch Normalization
    - Dropout rates (0.2, 0.3, 0.4)
    - Modest training-only Data Augmentation
    - Learning rates (0.001, 0.0005, 0.0001)
    - Optimizer comparison (Adam vs RMSprop)
    """
    return [
        OptimizationCandidate(
            name="cand_1_bn_drop03_adam_lr001",
            description="BatchNorm + Dropout(0.3) + Adam(lr=0.001)",
            use_batch_norm=True,
            dense_dropout_rate=0.3,
            conv_dropout_rate=0.0,
            use_augmentation=False,
            optimizer_name="adam",
            learning_rate=0.001,
        ),
        OptimizationCandidate(
            name="cand_2_bn_drop02_adam_lr001",
            description="BatchNorm + Dropout(0.2) + Adam(lr=0.001)",
            use_batch_norm=True,
            dense_dropout_rate=0.2,
            conv_dropout_rate=0.0,
            use_augmentation=False,
            optimizer_name="adam",
            learning_rate=0.001,
        ),
        OptimizationCandidate(
            name="cand_3_bn_drop04_adam_lr0005",
            description="BatchNorm + ConvDrop(0.2) + Dropout(0.4) + Adam(lr=0.0005)",
            use_batch_norm=True,
            dense_dropout_rate=0.4,
            conv_dropout_rate=0.2,
            use_augmentation=False,
            optimizer_name="adam",
            learning_rate=0.0005,
        ),
        OptimizationCandidate(
            name="cand_4_bn_aug_drop03_adam_lr001",
            description="BatchNorm + Modest Augmentation + Dropout(0.3) + Adam(lr=0.001)",
            use_batch_norm=True,
            dense_dropout_rate=0.3,
            conv_dropout_rate=0.0,
            use_augmentation=True,
            rotation_factor=0.03,
            translation_factor=0.05,
            optimizer_name="adam",
            learning_rate=0.001,
        ),
        OptimizationCandidate(
            name="cand_5_bn_drop03_rmsprop_lr0005",
            description="BatchNorm + Dropout(0.3) + RMSprop(lr=0.0005)",
            use_batch_norm=True,
            dense_dropout_rate=0.3,
            conv_dropout_rate=0.0,
            use_augmentation=False,
            optimizer_name="rmsprop",
            learning_rate=0.0005,
        ),
        OptimizationCandidate(
            name="cand_6_bn_drop03_adam_lr0001",
            description="BatchNorm + Dropout(0.3) + Adam(lr=0.0001)",
            use_batch_norm=True,
            dense_dropout_rate=0.3,
            conv_dropout_rate=0.0,
            use_augmentation=False,
            optimizer_name="adam",
            learning_rate=0.0001,
        ),
    ]


def select_recommended_batch_size(requested_batch_size: Optional[int] = None) -> int:
    """
    Selects a practical batch size compatible with available CPU/GPU hardware.
    """
    if requested_batch_size is not None:
        if not isinstance(requested_batch_size, int) or requested_batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {requested_batch_size}.")
        return requested_batch_size
    gpus = tf.config.list_physical_devices("GPU")
    return 128 if not gpus else 128


def _validate_train_val_only(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> None:
    """Validates train and validation arrays (4D CNN tensors + 1D labels)."""
    for split_name, x, y in [("train", x_train, y_train), ("val", x_val, y_val)]:
        if x.ndim != 4 or x.shape[1:] != (28, 28, 1):
            raise ValueError(
                f"{split_name} images must have shape (N, 28, 28, 1), got {x.shape}."
            )
        if y.ndim != 1 or len(x) != len(y):
            raise ValueError(
                f"{split_name} labels must be 1D matching image count ({len(x)}), got {y.shape}."
            )


def run_candidate_experiment(
    candidate: OptimizationCandidate,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    checkpoint_dir: str = "models/checkpoints/optimization",
    history_dir: str = "reports/optimization/histories",
    epochs: int = 15,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    early_stopping_patience: int = 4,
    verbose: int = 1,
) -> Dict[str, Any]:
    """
    Trains and validates a single CNN optimization candidate.

    Uses ONLY training and validation splits. Test data is never accessed.
    """
    candidate.validate()
    validate_training_config(epochs, batch_size, candidate.learning_rate, seed)
    _validate_train_val_only(x_train, y_train, x_val, y_val)

    set_reproducible_seed(seed)
    tf.keras.backend.clear_session()

    model = build_optimized_cnn_model(
        input_shape=(28, 28, 1),
        num_classes=10,
        use_batch_norm=candidate.use_batch_norm,
        dense_dropout_rate=candidate.dense_dropout_rate,
        conv_dropout_rate=candidate.conv_dropout_rate,
        use_augmentation=candidate.use_augmentation,
        rotation_factor=candidate.rotation_factor,
        translation_factor=candidate.translation_factor,
        optimizer_name=candidate.optimizer_name,
        learning_rate=candidate.learning_rate,
        model_name=f"CNN_{candidate.name}",
    )

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(history_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, f"{candidate.name}.keras")
    history_csv_path = os.path.join(history_dir, f"{candidate.name}_history.csv")

    callbacks = create_training_callbacks(
        checkpoint_path=checkpoint_path,
        early_stopping_patience=early_stopping_patience,
        reduce_lr_patience=2,
        reduce_lr_factor=0.5,
        min_lr=1e-6,
    )

    logger.info(
        "Running candidate '%s': %s (epochs=%d, batch_size=%d)",
        candidate.name,
        candidate.description,
        epochs,
        batch_size,
    )

    start_time = time.perf_counter()
    keras_history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        shuffle=True,
        verbose=verbose,
    )
    duration_seconds = time.perf_counter() - start_time

    history_dict = {
        key: [float(v) for v in values]
        for key, values in keras_history.history.items()
    }
    save_training_history_csv(history_dict, history_csv_path)

    val_losses = history_dict["val_loss"]
    val_accs = history_dict["val_accuracy"]
    train_accs = history_dict["accuracy"]
    train_losses = history_dict["loss"]

    best_idx = int(np.argmin(val_losses))
    best_epoch = best_idx + 1
    best_val_loss = float(val_losses[best_idx])
    best_val_accuracy = float(max(val_accs))
    val_acc_at_best_loss = float(val_accs[best_idx])
    train_acc_at_best = float(train_accs[best_idx])
    final_train_acc = float(train_accs[-1])
    final_train_loss = float(train_losses[-1])
    train_val_gap = float(final_train_acc - best_val_accuracy)

    result: Dict[str, Any] = {
        **asdict(candidate),
        "trainable_params": int(model.count_params()),
        "epochs_completed": len(val_losses),
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "best_val_loss": best_val_loss,
        "val_accuracy_at_best_loss": val_acc_at_best_loss,
        "train_accuracy_at_best_epoch": train_acc_at_best,
        "final_train_accuracy": final_train_acc,
        "final_train_loss": final_train_loss,
        "train_val_gap": train_val_gap,
        "duration_seconds": round(duration_seconds, 2),
        "checkpoint_path": checkpoint_path,
        "history_csv_path": history_csv_path,
        "history": history_dict,
    }

    logger.info(
        "Completed '%s' in %.2fs | Best val_acc=%.4f | Best val_loss=%.4f (epoch %d)",
        candidate.name,
        duration_seconds,
        best_val_accuracy,
        best_val_loss,
        best_epoch,
    )
    return result


def select_best_candidate(results: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], str]:
    """
    Selects the best candidate strictly using validation metrics.

    Ranking criteria:
    1. Highest `best_val_accuracy`
    2. Lowest `best_val_loss` (tie-breaker)
    3. Smallest `abs(train_val_gap)` (generalisation tie-breaker)

    Returns:
        (best_result_dict, human_readable_selection_reason)
    """
    if not results:
        raise ValueError("Cannot select best candidate from an empty results list.")

    ranked = sorted(
        results,
        key=lambda r: (
            -round(float(r["best_val_accuracy"]), 6),
            round(float(r["best_val_loss"]), 6),
            abs(float(r.get("train_val_gap", 0.0))),
        ),
    )
    best = ranked[0]
    reason = (
        f"Selected '{best['name']}' because it achieved the highest validation accuracy "
        f"({best['best_val_accuracy'] * 100:.2f}%) with best validation loss "
        f"{best['best_val_loss']:.4f} at epoch {best['best_epoch']} and a train-val "
        f"accuracy gap of {best['train_val_gap'] * 100:+.2f}%."
    )
    return best, reason


def promote_best_checkpoint(
    best_result: Dict[str, Any],
    target_checkpoint_path: str = "models/checkpoints/cnn_optimized_best.keras",
    target_final_model_path: str = "models/cnn_optimized_model.keras",
) -> Tuple[Tuple[int, ...], float, bool]:
    """
    Copies the winning candidate's checkpoint to the canonical optimized model
    locations and verifies loading and inference validity.
    """
    src_ckpt = best_result["checkpoint_path"]
    if not os.path.exists(src_ckpt):
        raise FileNotFoundError(f"Best candidate checkpoint not found: {src_ckpt}")

    os.makedirs(os.path.dirname(os.path.abspath(target_checkpoint_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(target_final_model_path)), exist_ok=True)

    shutil.copy2(src_ckpt, target_checkpoint_path)
    shutil.copy2(src_ckpt, target_final_model_path)

    loaded_model = tf.keras.models.load_model(target_checkpoint_path)
    shape, prob_sum, is_finite = verify_optimized_cnn_forward_pass(loaded_model, batch_size=4)
    if shape != (4, 10) or not is_finite or not np.isclose(prob_sum, 1.0, atol=1e-4):
        raise RuntimeError(
            f"Optimized model verification failed: shape={shape}, prob_sum={prob_sum}, finite={is_finite}"
        )
    logger.info(
        "Verified optimized checkpoint '%s': shape=%s, prob_sum=%.6f, finite=%s",
        target_checkpoint_path,
        shape,
        prob_sum,
        is_finite,
    )
    return shape, prob_sum, is_finite


def save_optimization_outputs(
    results: List[Dict[str, Any]],
    best_result: Dict[str, Any],
    selection_reason: str,
    reports_dir: str = "reports/optimization",
    baseline_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """
    Saves comparison CSV, best hyperparameters JSON, visualization PNGs, and
    the Phase 9 markdown report under `reports/optimization/`.
    """
    baseline = baseline_metrics or BASELINE_CNN_METRICS
    figures_dir = os.path.join(reports_dir, "figures")
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    # 1. Comparison CSV (without nested history dict)
    summary_cols = [
        "name",
        "description",
        "use_batch_norm",
        "dense_dropout_rate",
        "conv_dropout_rate",
        "use_augmentation",
        "optimizer_name",
        "learning_rate",
        "trainable_params",
        "epochs_completed",
        "best_epoch",
        "best_val_accuracy",
        "best_val_loss",
        "val_accuracy_at_best_loss",
        "final_train_accuracy",
        "final_train_loss",
        "train_val_gap",
        "duration_seconds",
    ]
    df = pd.DataFrame([{k: r[k] for k in summary_cols} for r in results])
    csv_path = os.path.join(reports_dir, "optimization_comparison.csv")
    df.to_csv(csv_path, index=False)

    # 2. Best hyperparameters JSON
    best_json_path = os.path.join(reports_dir, "best_hyperparameters.json")
    best_payload = {
        "selected_candidate": best_result["name"],
        "description": best_result["description"],
        "selection_reason": selection_reason,
        "hyperparameters": {
            "use_batch_norm": best_result["use_batch_norm"],
            "dense_dropout_rate": best_result["dense_dropout_rate"],
            "conv_dropout_rate": best_result["conv_dropout_rate"],
            "use_augmentation": best_result["use_augmentation"],
            "rotation_factor": best_result["rotation_factor"],
            "translation_factor": best_result["translation_factor"],
            "optimizer_name": best_result["optimizer_name"],
            "learning_rate": best_result["learning_rate"],
        },
        "validation_metrics": {
            "best_val_accuracy": best_result["best_val_accuracy"],
            "best_val_loss": best_result["best_val_loss"],
            "best_epoch": best_result["best_epoch"],
            "epochs_completed": best_result["epochs_completed"],
            "final_train_accuracy": best_result["final_train_accuracy"],
            "train_val_gap": best_result["train_val_gap"],
            "duration_seconds": best_result["duration_seconds"],
        },
        "baseline_comparison": {
            "baseline_val_accuracy": baseline["best_val_accuracy"],
            "baseline_val_loss": baseline["best_val_loss"],
            "val_accuracy_delta": round(
                best_result["best_val_accuracy"] - baseline["best_val_accuracy"], 6
            ),
            "val_loss_delta": round(
                best_result["best_val_loss"] - baseline["best_val_loss"], 6
            ),
            "improved_val_accuracy": bool(
                best_result["best_val_accuracy"] > baseline["best_val_accuracy"]
            ),
            "improved_val_loss": bool(
                best_result["best_val_loss"] < baseline["best_val_loss"]
            ),
        },
        "test_set_accessed": False,
    }
    with open(best_json_path, "w", encoding="utf-8") as f:
        json.dump(best_payload, f, indent=2)

    # 3. Charts
    best_hist = best_result["history"]
    epochs_range = range(1, len(best_hist["accuracy"]) + 1)

    acc_plot_path = os.path.join(figures_dir, "best_optimized_accuracy.png")
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, best_hist["accuracy"], marker="o", label="Train Accuracy")
    plt.plot(epochs_range, best_hist["val_accuracy"], marker="s", label="Validation Accuracy")
    plt.title(f"Best Optimized CNN ({best_result['name']}) — Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(acc_plot_path, dpi=150)
    plt.close()

    loss_plot_path = os.path.join(figures_dir, "best_optimized_loss.png")
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, best_hist["loss"], marker="o", label="Train Loss")
    plt.plot(epochs_range, best_hist["val_loss"], marker="s", label="Validation Loss")
    plt.title(f"Best Optimized CNN ({best_result['name']}) — Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(loss_plot_path, dpi=150)
    plt.close()

    # Candidate Validation Accuracy Comparison
    cand_names = [r["name"] for r in results] + ["baseline_cnn"]
    cand_accs = [r["best_val_accuracy"] * 100 for r in results] + [
        baseline["best_val_accuracy"] * 100
    ]
    colors = [
        "#2e86ab" if r["name"] != best_result["name"] else "#2ca02c" for r in results
    ] + ["#7f7f7f"]

    val_acc_cmp_path = os.path.join(figures_dir, "candidate_val_accuracy_comparison.png")
    plt.figure(figsize=(10, 5))
    bars = plt.barh(cand_names, cand_accs, color=colors)
    plt.xlabel("Best Validation Accuracy (%)")
    plt.title("Candidate Validation Accuracy Comparison (6,000 Validation Images)")
    plt.xlim(max(0, min(cand_accs) - 2), min(100, max(cand_accs) + 1.5))
    for bar, val in zip(bars, cand_accs):
        plt.text(val + 0.1, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center")
    plt.tight_layout()
    plt.savefig(val_acc_cmp_path, dpi=150)
    plt.close()

    # Candidate Validation Loss Comparison
    cand_losses = [r["best_val_loss"] for r in results] + [baseline["best_val_loss"]]
    val_loss_cmp_path = os.path.join(figures_dir, "candidate_val_loss_comparison.png")
    plt.figure(figsize=(10, 5))
    bars = plt.barh(cand_names, cand_losses, color=colors)
    plt.xlabel("Best Validation Loss (lower is better)")
    plt.title("Candidate Validation Loss Comparison (6,000 Validation Images)")
    for bar, val in zip(bars, cand_losses):
        plt.text(val + 0.002, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center")
    plt.tight_layout()
    plt.savefig(val_loss_cmp_path, dpi=150)
    plt.close()

    # Baseline vs Optimized Comparison
    bvo_path = os.path.join(figures_dir, "baseline_vs_optimized_comparison.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    labels = ["Phase 6 Baseline CNN", f"Optimized CNN\n({best_result['name']})"]
    axes[0].bar(
        labels,
        [baseline["best_val_accuracy"] * 100, best_result["best_val_accuracy"] * 100],
        color=["#7f7f7f", "#2ca02c"],
    )
    axes[0].set_ylabel("Validation Accuracy (%)")
    axes[0].set_title("Validation Accuracy")
    axes[0].set_ylim(
        max(0, min(baseline["best_val_accuracy"], best_result["best_val_accuracy"]) * 100 - 3),
        100,
    )
    axes[1].bar(
        labels,
        [baseline["best_val_loss"], best_result["best_val_loss"]],
        color=["#7f7f7f", "#2ca02c"],
    )
    axes[1].set_ylabel("Validation Loss")
    axes[1].set_title("Validation Loss")
    plt.suptitle("Baseline vs. Optimized CNN (Validation Split Only)")
    plt.tight_layout()
    plt.savefig(bvo_path, dpi=150)
    plt.close()

    # 4. Markdown Report
    report_path = os.path.join(reports_dir, "optimization_report.md")
    acc_delta = (best_result["best_val_accuracy"] - baseline["best_val_accuracy"]) * 100
    loss_delta = best_result["best_val_loss"] - baseline["best_val_loss"]
    improved_text = (
        f"Yes — validation accuracy changed by `{acc_delta:+.2f}%` and validation loss changed by `{loss_delta:+.4f}`."
        if best_result["best_val_accuracy"] > baseline["best_val_accuracy"]
        else f"No improvement over baseline accuracy (`{acc_delta:+.2f}%`, loss delta `{loss_delta:+.4f}`); results are reported as measured."
    )

    rows_md = "\n".join(
        f"| `{r['name']}` | {r['use_batch_norm']} | {r['dense_dropout_rate']} | "
        f"{r['use_augmentation']} | {r['optimizer_name'].upper()} | {r['learning_rate']} | "
        f"{r['best_val_accuracy']*100:.2f}% | {r['best_val_loss']:.4f} | {r['best_epoch']}/{r['epochs_completed']} | "
        f"{r['duration_seconds']:.2f}s |"
        for r in results
    )

    report_md = f"""# Phase 9 — CNN Model Optimization Report

> **Strict Methodology Notice:** All optimization experiments in Phase 9 were trained on the **54,000 training images** and evaluated strictly on the **6,000 validation images**. The **10,000 held-out test images** were previously evaluated in Phase 8 and were **deliberately excluded** from Phase 9 to prevent data leakage.

---

## 1. Baseline CNN Performance (Phase 6/7)
- **Architecture:** {baseline['architecture']}
- **Trainable Parameters:** `{baseline['trainable_params']:,}`
- **Best Validation Accuracy:** `{baseline['best_val_accuracy']*100:.2f}%`
- **Best Validation Loss:** `{baseline['best_val_loss']:.4f}` (Epoch `{baseline['best_epoch']}`)
- **Final Training Accuracy:** `{baseline['final_train_accuracy']*100:.2f}%`
- **Training Duration:** `{baseline['duration_seconds']:.2f}s`

---

## 2. Controlled Experiment Results (Validation Split Only)

| Candidate | BatchNorm | Dropout | Augmentation | Optimizer | LR | Best Val Acc | Best Val Loss | Best/Total Epochs | Duration |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{rows_md}

---

## 3. Selected Optimized Model
- **Selected Candidate:** `{best_result['name']}`
- **Configuration:** {best_result['description']}
- **Trainable Parameters:** `{best_result['trainable_params']:,}`
- **Best Validation Accuracy:** `{best_result['best_val_accuracy']*100:.2f}%`
- **Best Validation Loss:** `{best_result['best_val_loss']:.4f}`
- **Train-Validation Accuracy Gap:** `{best_result['train_val_gap']*100:+.2f}%`
- **Selection Rationale:** {selection_reason}
- **Baseline Comparison:** {improved_text}

---

## 4. Visualizations
- Best Optimized Accuracy Curve: [`figures/best_optimized_accuracy.png`](figures/best_optimized_accuracy.png)
- Best Optimized Loss Curve: [`figures/best_optimized_loss.png`](figures/best_optimized_loss.png)
- Candidate Validation Accuracy Comparison: [`figures/candidate_val_accuracy_comparison.png`](figures/candidate_val_accuracy_comparison.png)
- Candidate Validation Loss Comparison: [`figures/candidate_val_loss_comparison.png`](figures/candidate_val_loss_comparison.png)
- Baseline vs. Optimized Comparison: [`figures/baseline_vs_optimized_comparison.png`](figures/baseline_vs_optimized_comparison.png)

---

## 5. Limitations & Future Improvements
- **CPU Training Budget:** Experiments ran on CPU with `15` max epochs and `EarlyStopping(patience=4)` for practical runtime.
- **Future Directions:** Deeper 3-block CNNs, cosine-decay learning rate schedules, and learning-rate warmup could be explored in future iterations, followed by final held-out test evaluation in a dedicated post-optimization evaluation step.
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    return {
        "comparison_csv": csv_path,
        "best_hyperparameters_json": best_json_path,
        "optimization_report_md": report_path,
        "accuracy_plot": acc_plot_path,
        "loss_plot": loss_plot_path,
        "candidate_acc_plot": val_acc_cmp_path,
        "candidate_loss_plot": val_loss_cmp_path,
        "baseline_vs_optimized_plot": bvo_path,
    }
