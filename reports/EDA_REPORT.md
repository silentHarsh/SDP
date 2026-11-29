# Fashion-MNIST Exploratory Data Analysis (EDA) Report

> **Document Version:** 1.0  
> **Phase:** Phase 4 — Exploratory Data Analysis  
> **Authors:** SDP Engineering Team (Ayush, Harsh, Kunal, Krishna)  
> **Last Updated:** November 2026  

---

## 1. Introduction

Exploratory Data Analysis (EDA) is the foundational data science step of thoroughly examining, visualizing, and summarizing the underlying characteristics of a dataset before executing any transformations or modeling steps. 

For the **AI Approach for Fashion Image Classification Using Neural Networks** project, our goal in Phase 4 is to inspect the raw structure of the **Fashion-MNIST** benchmark, understand pixel distributions, observe visual inter-class similarities, and identify the inherent computer vision challenges that our future neural architectures (DNN and CNN) must overcome.

---

## 2. Dataset Description & Provenance

The **Fashion-MNIST** dataset was created by Zalando Research (Xiao et al., 2017) as an intentional drop-in replacement for the classic MNIST handwritten digits dataset. While sharing the exact spatial resolution and split partitions as MNIST, it presents a significantly more sophisticated visual recognition task involving real-world e-commerce retail apparel.

- **Origin / Provider:** Zalando Research
- **Total Dataset Volume:** 70,000 images
- **Train / Test Partition:** 60,000 training images (85.71%) and 10,000 testing images (14.29%)
- **Data Source Pipeline:** `src/data_loader.py` via `tf.keras.datasets.fashion_mnist`

---

## 3. Dataset Dimensions & Array Specifications

All measurements and statistical metrics below were calculated programmatically from the raw dataset:

| Dimension / Metric | Verified Value | Interpretation |
| :--- | :--- | :--- |
| **Training Image Array Shape** | `(60000, 28, 28)` | 60,000 2D grayscale rasters |
| **Training Label Array Shape** | `(60000,)` | 1D vector of category indices |
| **Testing Image Array Shape** | `(10000, 28, 28)` | 10,000 2D grayscale rasters |
| **Testing Label Array Shape** | `(10000,)` | 1D vector of category indices |
| **Spatial Resolution** | $28 \times 28$ pixels | Total of 784 pixels per image |
| **Color Channels** | 1 (Grayscale) | Monochromatic brightness values |
| **Data Type** | `uint8` | Unsigned 8-bit integers $[0, 255]$ |
| **Memory Footprint (Train)** | 44.86 MB | Highly lightweight; CPU-trainable |
| **Memory Footprint (Test)** | 7.48 MB | Fast evaluation throughput |

---

## 4. Class Distribution & Balance

A critical finding from our analysis is that **Fashion-MNIST is perfectly balanced**. There is zero class imbalance across all 10 categories in both the training and testing partitions:

| Class ID | Category Name | Training Count | % Train | Testing Count | % Test | Total Images |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **0** | **T-shirt/top** | 6,000 | 10.0% | 1,000 | 10.0% | 7,000 |
| **1** | **Trouser** | 6,000 | 10.0% | 1,000 | 10.0% | 7,000 |
| **2** | **Pullover** | 6,000 | 10.0% | 1,000 | 10.0% | 7,000 |
| **3** | **Dress** | 6,000 | 10.0% | 1,000 | 10.0% | 7,000 |
| **4** | **Coat** | 6,000 | 10.0% | 1,000 | 10.0% | 7,000 |
| **5** | **Sandal** | 6,000 | 10.0% | 1,000 | 10.0% | 7,000 |
| **6** | **Shirt** | 6,000 | 10.0% | 1,000 | 10.0% | 7,000 |
| **7** | **Sneaker** | 6,000 | 10.0% | 1,000 | 10.0% | 7,000 |
| **8** | **Bag** | 6,000 | 10.0% | 1,000 | 10.0% | 7,000 |
| **9** | **Ankle boot** | 6,000 | 10.0% | 1,000 | 10.0% | 7,000 |
| **Total**| **All 10 Categories** | **60,000** | **100%** | **10,000** | **100%** | **70,000** |

### Visualizations:
- Training Distribution: [`reports/figures/training_class_distribution.png`](figures/training_class_distribution.png)
- Testing Distribution: [`reports/figures/testing_class_distribution.png`](figures/testing_class_distribution.png)
- Train vs Test Comparison: [`reports/figures/train_test_comparison.png`](figures/train_test_comparison.png)

> **Key Takeaway:** Because each category has exactly 6,000 training examples and 1,000 testing examples, techniques such as synthetic oversampling (SMOTE), undersampling, or class-weighted cross-entropy loss are unnecessary. Accuracy and macro-averaged F1-score will be unskewed and directly comparable.

---

## 5. Pixel Intensity Analysis

Raw pixel values are represented as unsigned 8-bit integers ranging from 0 to 255:

| Metric | Overall Training Set | Foreground Pixels Only (Pixel > 0) |
| :--- | :---: | :---: |
| **Minimum Pixel Intensity** | `0` | `1` |
| **Maximum Pixel Intensity** | `255` | `255` |
| **Mean Intensity ($\mu$)** | `72.94` | `146.48` |
| **Standard Deviation ($\sigma$)** | `90.02` | `74.18` |
| **Sparsity (Zero Background)** | `50.21%` | — |

### Observations on Intensity:
1. **Bimodal Histogram:** The pixel intensity histogram ([`reports/figures/pixel_intensity_distribution.png`](figures/pixel_intensity_distribution.png)) displays an enormous spike at `0` representing the dark background (50.21% of all pixel values), followed by a broad distribution across the $[1, 255]$ range corresponding to foreground fabric, textures, and shading (mean foreground intensity of 146.48 with standard deviation 74.18).
2. **Foreground Coverage:** Approximately 49.79% of pixels correspond to non-zero apparel items. This balanced concentration of informative pixels in the central region of the $28 \times 28$ grid ensures high feature density for convolutional kernels.

---

## 6. Visual Observations & Category Morphologies

Inspection of the sample grid ([`reports/figures/sample_images_grid.png`](figures/sample_images_grid.png)) and class-wise samples ([`reports/figures/class_wise_samples.png`](figures/class_wise_samples.png)) yields important morphological findings:

### 1. Highly Distinct Categories (High Predicted Accuracy)
- **Class 1 (Trouser):** Features two elongated, parallel vertical column profiles with bilateral symmetry. Extremely distinct from all other items.
- **Class 8 (Bag):** Characterized by compact, boxy rectangular geometry often accompanied by thin arched strap/handle loops.
- **Class 3 (Dress):** Continuous flowing silhouette tapering outward towards the bottom hem, clearly distinguished from trousers or footwear.

### 2. High Inter-Class Confusion Clusters (Primary Classification Challenges)

#### A. The "Upper-Body Apparel" Confusion Cluster
The most significant classification challenge in Fashion-MNIST lies within the upper-body garment cluster:
- **Class 0 (T-shirt/top)**
- **Class 2 (Pullover)**
- **Class 4 (Coat)**
- **Class 6 (Shirt)**

**Why They Are Hard:**
At a low $28 \times 28$ resolution, all four categories share an identical high-level silhouette: a central rectangular torso accompanied by two lateral sleeves. The discriminative features are subtle:
- *Shirt vs. T-shirt:* Determined by collared neckline vs. crew/V-neck and the presence of vertical center buttons.
- *Coat vs. Pullover:* Distinguished by lapels, open front seams, and thicker exterior fabric folds.
- *Pullover vs. T-shirt:* Primarily distinguished by sleeve length and cuff termination.

#### B. The "Footwear" Confusion Cluster
- **Class 5 (Sandal)**
- **Class 7 (Sneaker)**
- **Class 9 (Ankle boot)**

**Why They Are Hard:**
All three share a horizontal bottom sole profile. The primary differences involve:
- *Sandal:* Distinct gaps between thin strap structures (high zero-pixel presence in interior foot regions).
- *Sneaker:* Enclosed, low-top ankle cut with curved toe profile.
- *Ankle boot:* Rigid, elevated shaft rising past the ankle line.

---

## 7. Training vs. Testing Consistency

Comparing the training set ($N = 60,000$) and testing set ($N = 10,000$) reveals:
- Exactly $6:1$ ratio preserved across all 10 categories.
- Identical bounding, scale centering, and intensity statistics.
- Test accuracy will serve as a strictly unbiased proxy for real-world generalization on this distribution.

---

## 8. Critical Findings for Future Phases

The insights acquired during Phase 4 directly determine our engineering roadmap for subsequent phases:

### Implications for Phase 5 (Data Preprocessing):
1. **Pixel Normalization ($X / 255.0$):**  
   Because raw pixel values reside in $[0, 255]$, failing to normalize would cause exploding gradients in deep neural networks. Normalizing maps values to the $[0.0, 1.0]$ range with zero background corresponding to numerical zero.
2. **Channel Dimension Formatting:**  
   TensorFlow's 2D convolution layers (`Conv2D`) require a 4D tensor input `(batch_size, 28, 28, 1)`. Phase 5 must reshape arrays to include the explicit grayscale channel dimension for CNNs while supporting a flattened `(batch_size, 784)` vector for baseline DNNs.

### Implications for Phase 6 (Model Architecture):
1. **Superiority of CNN over DNN:**  
   Because the hardest classification pairs (*Shirt* vs. *T-shirt/top*, *Pullover* vs. *Coat*) differ only in fine spatial cues (collars, buttons, lapels, cuffs), a fully connected DNN—which flattens spatial topology into 784 isolated inputs—will struggle. A **Convolutional Neural Network (CNN)** with localized $3 \times 3$ receptive fields and translation invariance is essential.
2. **Feature Map Depth:**  
   A multi-layer feature hierarchy (e.g., Conv block 1 with 32 filters detecting edges, Conv block 2 with 64 filters detecting garment contours and closures) will be required to separate the upper-body apparel cluster.

---

## 9. Conclusion

Phase 4 Exploratory Data Analysis has established:
1. Fashion-MNIST is a clean, 100% balanced, 70,000-image dataset with no missing values or corrupt records.
2. The dataset provides an ideal benchmark for comparing flat Dense Neural Networks (DNN) against spatial Convolutional Neural Networks (CNN).
3. The generated artifacts ([`reports/figures/`](figures/)) and executable notebook ([`notebooks/01_EDA.ipynb`](../notebooks/01_EDA.ipynb)) document these findings with full reproducibility.

Phase 4 is complete and the project is fully prepared for **Phase 5: Data Preprocessing**.
