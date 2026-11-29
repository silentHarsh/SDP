# Fashion-MNIST Dataset Documentation

> **Document Version:** 1.0  
> **Phase:** Phase 3 — Dataset Collection  
> **Last Updated:** November 2026  

---

## 1. Overview & Dataset Identity

**Fashion-MNIST** is an image dataset comprising 70,000 28×28 grayscale images of individual clothing items and accessories across 10 distinct categories.

- **Provider:** Zalando Research (Berlin, Germany)
- **Year Released:** 2017
- **Original Authors:** Han Xiao, Kashif Rasul, and Roland Vollgraf
- **Official Repository:** [https://github.com/zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist)
- **Primary Research Citation:**  
  *Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. arXiv preprint arXiv:1708.07747.*

---

## 2. Why Fashion-MNIST Was Created

The classic MNIST handwritten digits dataset (0–9) served for decades as the standard "Hello World" benchmark for computer vision. However, machine learning practitioners pointed out severe limitations:

1. **Too Simple:** Deep neural networks easily achieve > 99.5% accuracy on MNIST; simple linear classifiers achieve 92%.
2. **Overused:** Almost every algorithm was evaluated on digit recognition, failing to reveal model weaknesses on nuanced spatial textures.
3. **Not Representative of Modern CV Tasks:** Digits consist mostly of black background with white strokes, lacking textural variations, fabric folds, or silhouette ambiguities.

**Fashion-MNIST was created as a direct drop-in replacement**:
- Retains identical image dimensions ($28 \times 28$), channels (1, Grayscale), class count (10), and split ratio (60,000 / 10,000).
- Significantly more challenging: clothing items exhibit varied silhouettes, interior patterns, stitch textures, and subtle distinguishing edges.

---

## 3. Dataset Specifications

| Attribute | Specification | Programmatically Verified |
| :--- | :--- | :---: |
| **Total Images** | 70,000 | ✅ Yes |
| **Training Set Size** | 60,000 images (85.71%) | ✅ Yes |
| **Testing Set Size** | 10,000 images (14.29%) | ✅ Yes |
| **Image Resolution** | 28 × 28 pixels | ✅ Yes |
| **Color Space** | Grayscale (1 channel) | ✅ Yes |
| **Raw Pixel Range** | $[0, 255]$ (`uint8`) | ✅ Yes |
| **Classes** | 10 mutually exclusive fashion categories | ✅ Yes |
| **Class Balance** | Exactly 6,000 train / 1,000 test per class | ✅ Yes |
| **Missing Values / NaNs** | None (0 missing records) | ✅ Yes |

---

## 4. Class Taxonomy & Descriptions

The 10 categories are mapped to integer labels $0$ through $9$:

| Label ID | Class Name | Description | Key Visual Characteristics | Common Confusion Pairs |
| :---: | :--- | :--- | :--- | :--- |
| **0** | **T-shirt/top** | Casual tops, short-sleeved shirts | Wide neckline, short sleeves, straight torso silhouette | Class 6 (Shirt), Class 2 (Pullover) |
| **1** | **Trouser** | Pants, jeans, formal trousers | Distinct long vertical legs, bilateral symmetry | Least confusable; high accuracy |
| **2** | **Pullover** | Sweaters, sweatshirts, jumpers | Long sleeves, thicker torso texture, crew/V-neck | Class 4 (Coat), Class 6 (Shirt) |
| **3** | **Dress** | One-piece women's garments | Continuous vertical drape from shoulders or chest to hem | Class 0 (T-shirt/top), Class 4 (Coat) |
| **4** | **Coat** | Jackets, blazers, overcoats | Open collar, outer seams, long sleeves, thicker fabric profile | Class 2 (Pullover), Class 6 (Shirt) |
| **5** | **Sandal** | Open-toed footwear | Thin straps, visible gaps, low heel | Class 7 (Sneaker), Class 9 (Ankle boot) |
| **6** | **Shirt** | Formal button-up shirts | Collar flaps, vertical button line, wrist cuffs | Class 0 (T-shirt/top), Class 2 (Pullover) |
| **7** | **Sneaker** | Athletic sports shoes | Thick sole, low ankle cut, curved toe | Class 5 (Sandal), Class 9 (Ankle boot) |
| **8** | **Bag** | Handbags, tote bags, backpacks | Closed compact volume, handles or carrying straps | Unique silhouette; high accuracy |
| **9** | **Ankle boot** | Closed high-top boots | High shaft covering the ankle, rigid heel and sole | Class 7 (Sneaker), Class 5 (Sandal) |

---

## 5. Dataset Loading & Organization in This Repository

### 5.1 Programmatic Access via `src/data_loader.py`
The dataset is loaded directly using Keras API:
```python
from src.data_loader import load_raw_fashion_mnist, verify_dataset_integrity

# Load training and test splits
(x_train, y_train), (x_test, y_test) = load_raw_fashion_mnist()

# Perform automated integrity verification
verify_dataset_integrity(x_train, y_train, x_test, y_test)
```

### 5.2 Standalone Dataset Inspection
Run the inspection tool from project root:
```powershell
.\.venv\Scripts\python scripts/inspect_dataset.py
```

### 5.3 Automated Unit Testing
Run the complete test suite:
```powershell
.\.venv\Scripts\python -m unittest tests/test_data_loader.py -v
```

---

## 6. Dataset Storage & Git Tracking Policies

- Raw binary files (`*.gz`, `*.idx`, `*.ubyte`) downloaded to the user's local cache directory (`~/.keras/datasets/fashion-mnist/`) are **strictly excluded** from Git version control.
- In-tree directories (`data/raw/` and `data/processed/`) are protected by `.gitignore` so no multi-megabyte binary dumps are pushed to GitHub.
- Tracking is preserved exclusively through metadata and code artifacts (`data/README.md`, `src/data_loader.py`).

---

## 7. Known Limitations & Research Observations

1. **Grayscale Simplification:** Real-world fashion classification heavily leverages color information. In Fashion-MNIST, items must be distinguished solely by silhouette, texture gradients, and shape boundaries.
2. **Fixed Low Resolution:** $28 \times 28$ resolution averages out fine details like fabric grain, buttons, or stitching patterns.
3. **Centering & Sizing Normalization:** Products have been pre-centered and scale-standardized against a solid white background (inverted so background is black 0, product is white/gray > 0). Real photos often feature complex background clutter.
