"""
scripts/generate_eda_figures.py
Generate and save all 6 required EDA visualizations into reports/figures/:
1. sample_images_grid.png (25 training samples in 5x5 grid)
2. training_class_distribution.png (Bar chart of training classes)
3. testing_class_distribution.png (Bar chart of testing classes)
4. pixel_intensity_distribution.png (Histogram and statistics of pixel intensities)
5. class_wise_samples.png (Multiple samples per category)
6. train_test_comparison.png (Side-by-side comparison of train vs test distributions)
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data_loader import load_raw_fashion_mnist, LABEL_NAMES

def main():
    figures_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reports", "figures"))
    os.makedirs(figures_dir, exist_ok=True)
    print(f"Saving figures to: {figures_dir}")

    # Load raw dataset
    (x_train, y_train), (x_test, y_test) = load_raw_fashion_mnist()

    # Styling settings
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#cccccc"
    plt.rcParams["axes.linewidth"] = 0.8

    class_names = [LABEL_NAMES[i] for i in range(10)]

    # -------------------------------------------------------------
    # 1. sample_images_grid.png (5x5 grid of 25 training images)
    # -------------------------------------------------------------
    print("Generating 1. sample_images_grid.png...")
    fig, axes = plt.subplots(5, 5, figsize=(10, 10))
    fig.suptitle("Fashion-MNIST: Sample Training Images (25 Random Samples)", fontsize=16, fontweight="bold", y=0.95)
    
    # Use fixed seed for deterministic reproducibility
    np.random.seed(42)
    sample_indices = np.random.choice(len(x_train), 25, replace=False)

    for idx, ax in zip(sample_indices, axes.flat):
        img = x_train[idx]
        lbl = y_train[idx]
        ax.imshow(img, cmap="gray", interpolation="nearest")
        ax.set_title(f"{LABEL_NAMES[lbl]} ({lbl})", fontsize=10, pad=4)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig1_path = os.path.join(figures_dir, "sample_images_grid.png")
    fig.savefig(fig1_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig1_path}")

    # -------------------------------------------------------------
    # 2. training_class_distribution.png
    # -------------------------------------------------------------
    print("Generating 2. training_class_distribution.png...")
    train_counts = [int(np.sum(y_train == i)) for i in range(10)]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(class_names, train_counts, color="#3498db", edgecolor="#2980b9", width=0.6)
    ax.set_title("Training Set Class Distribution (Total: 60,000 Images)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Fashion Category", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Images", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 7000)
    plt.xticks(rotation=30, ha="right", fontsize=10)

    # Annotate bar values
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 100, f"{yval:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    fig2_path = os.path.join(figures_dir, "training_class_distribution.png")
    fig.savefig(fig2_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig2_path}")

    # -------------------------------------------------------------
    # 3. testing_class_distribution.png
    # -------------------------------------------------------------
    print("Generating 3. testing_class_distribution.png...")
    test_counts = [int(np.sum(y_test == i)) for i in range(10)]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(class_names, test_counts, color="#2ecc71", edgecolor="#27ae60", width=0.6)
    ax.set_title("Testing Set Class Distribution (Total: 10,000 Images)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Fashion Category", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Images", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1200)
    plt.xticks(rotation=30, ha="right", fontsize=10)

    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 15, f"{yval:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    fig3_path = os.path.join(figures_dir, "testing_class_distribution.png")
    fig.savefig(fig3_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig3_path}")

    # -------------------------------------------------------------
    # 4. pixel_intensity_distribution.png
    # -------------------------------------------------------------
    print("Generating 4. pixel_intensity_distribution.png...")
    # Calculate global intensity metrics
    flat_pixels = x_train.flatten()
    min_val = int(flat_pixels.min())
    max_val = int(flat_pixels.max())
    mean_val = float(flat_pixels.mean())
    std_val = float(flat_pixels.std())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Fashion-MNIST: Pixel Intensity Analysis", fontsize=15, fontweight="bold")

    # Histogram of all pixels
    ax1.hist(flat_pixels, bins=50, color="#9b59b6", edgecolor="#8e44ad", alpha=0.85)
    ax1.set_title("Overall Pixel Intensity Histogram", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Pixel Value (0 = Black Background, 255 = White)", fontsize=10)
    ax1.set_ylabel("Frequency", fontsize=10)
    ax1.axvline(mean_val, color="red", linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.2f}")
    ax1.legend(loc="upper right")

    # Overlay density for selected contrasting categories: T-shirt vs Trouser vs Sneaker vs Bag
    sample_classes = [0, 1, 7, 8]
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]
    for c_id, col in zip(sample_classes, colors):
        subset = x_train[y_train == c_id].flatten()
        # Non-background pixels (pixels > 10) to observe fabric intensity variations
        foreground_pixels = subset[subset > 10]
        sns.kdeplot(foreground_pixels, ax=ax2, label=f"{LABEL_NAMES[c_id]} (foreground)", color=col, linewidth=1.8)

    ax2.set_title("Foreground Pixel Intensity Density (Selected Classes)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Pixel Value (> 10)", fontsize=10)
    ax2.set_ylabel("Density", fontsize=10)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    fig4_path = os.path.join(figures_dir, "pixel_intensity_distribution.png")
    fig.savefig(fig4_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig4_path}")

    # -------------------------------------------------------------
    # 5. class_wise_samples.png (10 rows x 5 columns)
    # -------------------------------------------------------------
    print("Generating 5. class_wise_samples.png...")
    fig, axes = plt.subplots(10, 5, figsize=(10, 16))
    fig.suptitle("Fashion-MNIST: 5 Representative Samples Per Category", fontsize=16, fontweight="bold", y=0.99)

    for c_id in range(10):
        c_indices = np.where(y_train == c_id)[0][:5]
        for col_idx, img_idx in enumerate(c_indices):
            ax = axes[c_id, col_idx]
            ax.imshow(x_train[img_idx], cmap="gray", interpolation="nearest")
            if col_idx == 0:
                ax.set_ylabel(f"{LABEL_NAMES[c_id]}\n(ID: {c_id})", rotation=0, labelpad=45, va="center", fontsize=10, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout(rect=[0.05, 0.02, 1, 0.98])
    fig5_path = os.path.join(figures_dir, "class_wise_samples.png")
    fig.savefig(fig5_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig5_path}")

    # -------------------------------------------------------------
    # 6. train_test_comparison.png
    # -------------------------------------------------------------
    print("Generating 6. train_test_comparison.png...")
    fig, ax = plt.subplots(figsize=(12, 6))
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
    fig6_path = os.path.join(figures_dir, "train_test_comparison.png")
    fig.savefig(fig6_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig6_path}")

    print("\nAll 6 figures generated successfully!")
    print(f"Overall pixel statistics: Min={min_val}, Max={max_val}, Mean={mean_val:.2f}, Std={std_val:.2f}")

if __name__ == "__main__":
    main()
