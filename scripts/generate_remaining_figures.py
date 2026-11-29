"""
scripts/generate_remaining_figures.py
Generate figure 4 (pixel intensity distribution), figure 5 (class-wise samples), and figure 6 (train/test comparison).
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data_loader import load_raw_fashion_mnist, LABEL_NAMES

def main():
    figures_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reports", "figures"))
    (x_train, y_train), (x_test, y_test) = load_raw_fashion_mnist()
    class_names = [LABEL_NAMES[i] for i in range(10)]

    # 4. pixel_intensity_distribution.png
    print("Generating pixel_intensity_distribution.png...")
    flat_pixels = x_train.flatten()
    mean_val = float(flat_pixels.mean())
    std_val = float(flat_pixels.std())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Fashion-MNIST: Pixel Intensity Analysis", fontsize=15, fontweight="bold")

    # Histogram of all 60,000 images
    ax1.hist(flat_pixels, bins=50, color="#9b59b6", edgecolor="#8e44ad", alpha=0.85)
    ax1.set_title("Overall Pixel Intensity Histogram", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Pixel Value (0 = Black Background, 255 = White)", fontsize=10)
    ax1.set_ylabel("Frequency", fontsize=10)
    ax1.axvline(mean_val, color="red", linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.2f}")
    ax1.legend(loc="upper right")

    # Subsampled non-zero foreground pixel distributions
    sample_classes = [0, 1, 7, 8]
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]
    for c_id, col in zip(sample_classes, colors):
        subset = x_train[y_train == c_id][:1000].flatten()
        fg = subset[subset > 10]
        # Fast histogram-based density estimation
        counts, bin_edges = np.histogram(fg, bins=40, density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        ax2.plot(bin_centers, counts, label=f"{LABEL_NAMES[c_id]} (foreground)", color=col, linewidth=2)

    ax2.set_title("Foreground Pixel Intensity Distribution (Selected Classes)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Pixel Value (> 10)", fontsize=10)
    ax2.set_ylabel("Probability Density", fontsize=10)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "pixel_intensity_distribution.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved pixel_intensity_distribution.png")

    # 5. class_wise_samples.png (10 rows x 5 columns)
    print("Generating class_wise_samples.png...")
    fig, axes = plt.subplots(10, 5, figsize=(10, 15))
    fig.suptitle("Fashion-MNIST: 5 Representative Samples Per Category", fontsize=15, fontweight="bold", y=0.99)

    for c_id in range(10):
        c_indices = np.where(y_train == c_id)[0][:5]
        for col_idx, img_idx in enumerate(c_indices):
            ax = axes[c_id, col_idx]
            ax.imshow(x_train[img_idx], cmap="gray", interpolation="nearest")
            if col_idx == 0:
                ax.set_ylabel(f"{LABEL_NAMES[c_id]}\n(ID: {c_id})", rotation=0, labelpad=45, va="center", fontsize=9, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout(rect=[0.05, 0.02, 1, 0.98])
    fig.savefig(os.path.join(figures_dir, "class_wise_samples.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved class_wise_samples.png")

    # 6. train_test_comparison.png
    print("Generating train_test_comparison.png...")
    train_counts = [int(np.sum(y_train == i)) for i in range(10)]
    test_counts = [int(np.sum(y_test == i)) for i in range(10)]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(class_names))
    width = 0.35

    rects1 = ax.bar(x - width/2, train_counts, width, label="Training (Total: 60,000)", color="#3498db", edgecolor="#2980b9")
    rects2 = ax.bar(x + width/2, [c * 6 for c in test_counts], width, label="Testing (Scaled x6 for 1:6 comparison)", color="#e67e22", edgecolor="#d35400")

    ax.set_title("Training vs. Testing Class Distribution Comparison", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Fashion Category", fontsize=11, fontweight="bold")
    ax.set_ylabel("Sample Count", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=10)
    ax.set_ylim(0, 7500)
    ax.legend(loc="upper right", fontsize=11)

    for bar in rects1:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 100, f"{yval:,}", ha="center", va="bottom", fontsize=8)

    for bar in rects2:
        yval = bar.get_height()
        orig = int(yval / 6)
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 100, f"({orig:,})", ha="center", va="bottom", fontsize=8, color="#d35400")

    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "train_test_comparison.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved train_test_comparison.png")

if __name__ == "__main__":
    main()
