"""
scripts/inspect_dataset.py — Standalone Dataset Inspection Script
================================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 3 — Dataset Collection

This script inspects the Fashion-MNIST dataset and outputs a comprehensive
verification report confirming dataset integrity and key characteristics.
"""

import sys
import os

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import (
    load_raw_fashion_mnist,
    verify_dataset_integrity,
    LABEL_NAMES,
    EXPECTED_TRAIN_COUNT,
    EXPECTED_TEST_COUNT,
)


def main():
    print("\n" + "=" * 70)
    print("        SDP PROJECT — FASHION-MNIST DATASET INSPECTION (PHASE 3)")
    print("=" * 70)
    print("  Dataset Name          : Fashion-MNIST (Zalando Research)")
    print("  Source                : tf.keras.datasets.fashion_mnist")
    print("  Official Repository   : https://github.com/zalandoresearch/fashion-mnist")
    print("-" * 70)

    try:
        (x_train, y_train), (x_test, y_test) = load_raw_fashion_mnist()
    except Exception as exc:
        print(f"\n❌ FATAL: Could not load dataset: {exc}")
        sys.exit(1)

    # Detailed statistics
    total_images = x_train.shape[0] + x_test.shape[0]
    height, width = x_train.shape[1], x_train.shape[2]
    unique_labels = sorted(list(set(y_train)))

    print(f"\n  [1] Sample Counts:")
    print(f"      - Total Images      : {total_images:,}")
    print(f"      - Training Set      : {x_train.shape[0]:,} images")
    print(f"      - Testing Set       : {x_test.shape[0]:,} images")
    print(f"      - Train/Test Split  : {x_train.shape[0]/total_images*100:.1f}% / {x_test.shape[0]/total_images*100:.1f}%")

    print(f"\n  [2] Dimensions & Encoding:")
    print(f"      - Image Resolution  : {height} × {width} pixels (Grayscale)")
    print(f"      - Image Array Dtype : {x_train.dtype}")
    print(f"      - Pixel Value Range : [{x_train.min()}, {x_train.max()}]")
    print(f"      - Label Array Dtype : {y_train.dtype}")
    print(f"      - Number of Classes : {len(unique_labels)}")

    print(f"\n  [3] Category Manifest & Per-Class Sample Counts:")
    print(f"      {'ID':<4} {'Class Name':<16} {'Train Count':<14} {'Test Count':<12} {'Total':<10}")
    print("      " + "-" * 56)
    for cid in unique_labels:
        name = LABEL_NAMES[cid]
        tr_c = int((y_train == cid).sum())
        te_c = int((y_test == cid).sum())
        print(f"      {cid:<4} {name:<16} {tr_c:<14,} {te_c:<12,} {tr_c + te_c:<10,}")

    print("\n  [4] Running Integrity Verification...")
    try:
        verify_dataset_integrity(x_train, y_train, x_test, y_test, verbose=False)
        print("      ✅ All shape, type, range, and balance assertions PASSED!")
    except Exception as err:
        print(f"      ❌ Integrity check FAILED: {err}")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("  OVERALL STATUS: PASS ✅ (Dataset is ready for Phase 4 EDA)")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
