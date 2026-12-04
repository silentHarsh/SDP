"""
scripts/optimize_models.py — CNN Optimization CLI Entry Point (Phase 9)
=====================================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 9 — Model Optimization

Runs controlled CNN optimization experiments using ONLY the 54,000 training
images and 6,000 validation images, selects the best candidate by validation
metrics, saves `models/checkpoints/cnn_optimized_best.keras`, and generates all
reports and figures under `reports/optimization/`.

CRITICAL DATA LEAKAGE RULE:
    The 10,000 held-out test images are NEVER loaded or accessed here.
"""

import os
import sys
import argparse
from typing import List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from src.preprocessing import load_processed_data, run_full_preprocessing_pipeline
from src.optimization import (
    BASELINE_CNN_METRICS,
    get_default_candidates,
    promote_best_checkpoint,
    run_candidate_experiment,
    save_optimization_outputs,
    select_best_candidate,
    select_recommended_batch_size,
)


def parse_args() -> argparse.Namespace:
    """Parses CLI arguments for Phase 9 optimization."""
    parser = argparse.ArgumentParser(
        description="Run controlled Phase 9 CNN optimization experiments (validation-only)."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Maximum training epochs per candidate (default: 15).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Mini-batch size (default: auto-selected for hardware, 128).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=4,
        help="EarlyStopping patience on val_loss (default: 4).",
    )
    return parser.parse_args()


def main() -> None:
    """Executes the Phase 9 optimization pipeline."""
    args = parse_args()
    batch_size = select_recommended_batch_size(args.batch_size)

    processed_path = os.path.join("data", "processed", "fashion_mnist_processed.npz")
    if os.path.exists(processed_path):
        data = load_processed_data(processed_path)
    else:
        data = run_full_preprocessing_pipeline(random_state=args.seed, save_output=True)

    # STRICT ISOLATION: Extract ONLY training and validation splits.
    x_train = data["x_train_cnn"]
    y_train = data["y_train"]
    x_val = data["x_val_cnn"]
    y_val = data["y_val"]
    del data  # Drop reference to any test arrays immediately

    print(
        f"Loaded train={x_train.shape}, val={x_val.shape} "
        f"(test set strictly excluded). Batch size={batch_size}, Max epochs={args.epochs}"
    )

    candidates = get_default_candidates()
    results: List[dict] = []

    for idx, candidate in enumerate(candidates, start=1):
        print(f"\n[{idx}/{len(candidates)}] Running {candidate.name}: {candidate.description}")
        res = run_candidate_experiment(
            candidate=candidate,
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            epochs=args.epochs,
            batch_size=batch_size,
            seed=args.seed,
            early_stopping_patience=args.patience,
            verbose=2,
        )
        results.append(res)
        print(
            f" -> Best Val Acc: {res['best_val_accuracy']*100:.2f}% | "
            f"Best Val Loss: {res['best_val_loss']:.4f} | "
            f"Epoch: {res['best_epoch']}/{res['epochs_completed']} | "
            f"Duration: {res['duration_seconds']:.2f}s"
        )

    best_result, selection_reason = select_best_candidate(results)
    shape, prob_sum, is_finite = promote_best_checkpoint(best_result)
    artifacts = save_optimization_outputs(
        results=results,
        best_result=best_result,
        selection_reason=selection_reason,
        baseline_metrics=BASELINE_CNN_METRICS,
    )

    print("\n" + "=" * 72)
    print("PHASE 9 OPTIMIZATION SUMMARY (VALIDATION SPLIT ONLY)")
    print("=" * 72)
    print(
        f"Baseline CNN   -> Val Acc: {BASELINE_CNN_METRICS['best_val_accuracy']*100:.2f}% | "
        f"Val Loss: {BASELINE_CNN_METRICS['best_val_loss']:.4f}"
    )
    print(
        f"Selected Model -> {best_result['name']} | "
        f"Val Acc: {best_result['best_val_accuracy']*100:.2f}% | "
        f"Val Loss: {best_result['best_val_loss']:.4f}"
    )
    print(f"Reason: {selection_reason}")
    print(f"Verified checkpoint forward pass: shape={shape}, prob_sum={prob_sum:.6f}, finite={is_finite}")
    print(f"Report saved to: {artifacts['optimization_report_md']}")


if __name__ == "__main__":
    main()
