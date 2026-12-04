# Final Project Report
## AI Approach for Fashion Image Classification Using Neural Networks

> **Team:** Ayush Anjan Choudhary (`1DS25AI018`), Harsh Kumawat (`1DS25AI038`), Kunal Kumar Singh (`1DS25AI051`), Krishna Arora (`1DS25AI050`)  
> **Institution:** Dayananda Sagar University — B.E. Artificial Intelligence & Machine Learning (2025–2026)  
> **Repository:** https://github.com/silentHarsh/SDP  
> **Live Application:** https://sdp-zqku.onrender.com/  
> **Date:** December 4, 2026

---

## 1. Abstract
This project designs, trains, evaluates, optimizes, and deploys a deep learning system for automated fashion item classification using the **Fashion-MNIST** benchmark dataset (`70,000` grayscale `28×28` images across `10` apparel categories). Starting from a baseline Deep Neural Network (`FashionMNIST_DNN`, `567,434` parameters) and a 2-block Convolutional Neural Network (`FashionMNIST_CNN`, `225,034` parameters), we evaluate generalization on a strictly isolated `10,000`-image test set (`88.38%` DNN vs. `91.82%` CNN test accuracy). We then perform validation-only CNN optimization—combining Batch Normalization, convolutional and dense Dropout, and learning-rate tuning—improving validation accuracy from `92.10%` to **`92.47%`** and reducing validation loss from `0.2284` to **`0.2076`**. Finally, the optimized model is served through an interactive Streamlit web application deployed on Render.

---

## 2. Introduction
Visual garment categorization is foundational for e-commerce catalog tagging, inventory management, and visual search. Traditional rule-based image features struggle with intra-class variation across upper-body garments such as *T-shirt/top*, *Pullover*, *Coat*, and *Shirt*. Neural networks—especially Convolutional Neural Networks (CNNs)—automatically learn hierarchical spatial features (edges, textures, collars, straps, soles) directly from pixel grids.

---

## 3. Problem Statement
Given a `28×28` grayscale image (or user-uploaded clothing photo converted to `28×28` grayscale), accurately classify the item into one of 10 Fashion-MNIST categories while preventing data leakage during training/tuning and delivering real-time predictions with interpretable confidence scores in a public web application.

---

## 4. Objectives
1. Build a reproducible, leak-free data loading and preprocessing pipeline for Fashion-MNIST.
2. Compare a flat Deep Neural Network (DNN) against a spatial Convolutional Neural Network (CNN).
3. Evaluate baseline models once on the held-out `10,000`-image test set using accuracy, loss, precision, recall, F1-score, and confusion matrices.
4. Optimize the CNN strictly on the `6,000`-image validation split using Batch Normalization, Dropout tuning, modest training-only data augmentation, learning-rate scheduling, and optimizer comparison.
5. Deploy the finalized classifier as a tested, accessible Streamlit web application.

---

## 5. Dataset Description
- **Dataset:** Fashion-MNIST (`tf.keras.datasets.fashion_mnist`)
- **Total Images:** `70,000` (`28×28` single-channel grayscale, `uint8` `[0, 255]`)
- **Splits Used:**
  - **Training Split:** `54,000` images (90% stratified from the 60,000-image training pool, `seed=42`)
  - **Validation Split:** `6,000` images (10% stratified, used for early stopping and Phase 9 optimization)
  - **Held-Out Test Split:** `10,000` images (1,000 per class; strictly isolated until Phase 8 evaluation)
- **Classes (0–9):** `0: T-shirt/top`, `1: Trouser`, `2: Pullover`, `3: Dress`, `4: Coat`, `5: Sandal`, `6: Shirt`, `7: Sneaker`, `8: Bag`, `9: Ankle boot`.

---

## 6. Methodology
The project follows a disciplined 12-phase engineering lifecycle:
1. Planning & environment setup (Phases 1–2)
2. Dataset ingestion, EDA, and preprocessing (Phases 3–5)
3. Progressive model design: DNN before CNN (Phase 6)
4. Reproducible training with `EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau` (Phase 7)
5. Unbiased held-out test evaluation (Phase 8)
6. Validation-only CNN hyperparameter and architecture optimization (Phase 9)
7. Streamlit frontend/backend development & Render deployment (Phase 10)
8. End-to-end integration, error-handling, and live deployment testing (Phase 11)
9. Final documentation, audit, and academic packaging (Phase 12)

---

## 7. Data Preprocessing
Implemented in `src/preprocessing.py` and mirrored for live inference in `app/utils.py`:
- Validate non-empty arrays, shape integrity, label bounds `[0, 9]`, and absence of `NaN`/`Inf`.
- Convert RGB/RGBA/palette user uploads to single-channel grayscale (`L`), compositing alpha onto a black background, and resize to `28×28` (LANCZOS).
- Normalize pixel values from `[0, 255]` to `[0.0, 1.0]` (`float32`).
- Provide an opt-in brightness inversion toggle (`1.0 - x`) for dark garments on bright white backgrounds.
- Reshape to `(N, 784)` for DNN and `(N, 28, 28, 1)` for CNN.

---

## 8. Model Development
- **Baseline DNN (`FashionMNIST_DNN`, `src/model_dnn.py`):** `Dense(512, ReLU) -> Dropout(0.2) -> Dense(256, ReLU) -> Dropout(0.2) -> Dense(128, ReLU) -> Dense(10, Softmax)` (`567,434` parameters).
- **Baseline CNN (`FashionMNIST_CNN`, `src/model_cnn.py`):** `Conv2D(32, 3×3, ReLU) -> MaxPool(2×2) -> Conv2D(64, 3×3, ReLU) -> MaxPool(2×2) -> Flatten -> Dense(128, ReLU) -> Dropout(0.3) -> Dense(10, Softmax)` (`225,034` parameters).

---

## 9. Model Optimization (Phase 9)
Implemented in `src/model_cnn_optimized.py` and `src/optimization.py` using **validation metrics only** (`54,000` train / `6,000` val; `10,000` test images excluded):
- Tested 6 controlled candidates varying **Batch Normalization**, **Dropout** (`0.2`, `0.3`, `0.4` + conv dropout `0.2`), **modest training-only Data Augmentation** (`RandomRotation(0.03)`, `RandomTranslation(0.05)`), **learning rates** (`0.001`, `0.0005`, `0.0001`), and **optimizers** (`Adam` vs `RMSprop`).
- **Selected Candidate (`cand_3_bn_drop04_adam_lr0005`):**
  - `Conv2D(32, same) -> BatchNorm -> ReLU -> MaxPool -> Dropout(0.2)`
  - `Conv2D(64, same) -> BatchNorm -> ReLU -> MaxPool -> Dropout(0.2)`
  - `Flatten -> Dense(128) -> BatchNorm -> ReLU -> Dropout(0.4) -> Dense(10, Softmax)` (`422,314` parameters)
  - Optimizer: `Adam(learning_rate=0.0005)` with `ReduceLROnPlateau` and `EarlyStopping`.

---

## 10. Application Architecture
- **`app/app.py`:** Streamlit multi-tab UI (`Classify Image`, `Phase 8 Evaluation Dashboard`, `About & Architecture`) with model selector, opt-in background inversion, `Clear / Reset Selection` button, Top-1 metric, Top-3 progress bars, and 10-class probability bar chart.
- **`app/utils.py`:** Relative-path model discovery, `@st.cache_resource` caching, safe PIL decoding (`PNG`, `JPG`, `JPEG`, `WebP`, 15 MB cap, decompression-bomb guard), and sanitized error handling.

---

## 11. Deployment
Deployed on **Render** at https://sdp-zqku.onrender.com/ using `render.yaml`, `.python-version` (`3.11.11`), `requirements-render.txt`, and tracked checkpoint `models/checkpoints/cnn_optimized_best.keras`.

---

## 12. Results and Discussion

### A. Phase 7 & 8 Baseline Results (Separate Splits)
| Model | Train Accuracy | Val Accuracy (Phase 7) | Test Accuracy (Phase 8) | Test Loss (Phase 8) | Macro F1 (Phase 8) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DNN** | `92.38%` | `89.65%` | `88.38%` | `0.3332` | `88.45%` |
| **CNN** | `95.85%` | `92.10%` | `91.82%` | `0.2589` | `91.83%` |

The baseline CNN outperformed the DNN by **`+3.44%`** on the held-out test set while using `60%` fewer parameters (`225,034` vs `567,434`), confirming that 2D convolutions capture garment spatial structure better than flattened dense layers.

### B. Phase 9 CNN Optimization Results (Validation Split Only)
| Model | Train Accuracy | Best Val Accuracy | Best Val Loss | Train–Val Gap |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline CNN (Phase 6/7)** | `95.85%` | `92.10%` | `0.2284` | `+3.75%` |
| **Optimized CNN (`cand_3_bn_drop04_adam_lr0005`)** | `92.90%` | **`92.47%`** (`+0.37%`) | **`0.2076`** (`-0.0208`) | **`+0.43%`** |

Batch Normalization with convolutional + dense dropout (`0.2` / `0.4`) and `Adam(0.0005)` both improved validation accuracy/loss and sharply reduced the train–validation generalization gap from `+3.75%` to `+0.43%`.

### C. Phase 11 Integration & Performance Results
- **Automated Test Suite:** `55 / 55` unit and integration tests passed (`scripts/run_phase11_tests.py`).
- **Local CPU Latency (`cnn_optimized_best.keras`):** `785.06 ms` model load (cached), `1.47 ms` preprocessing, `18.77 ms` mean inference.

---

## 13. Limitations
- **Dataset Domain:** Fashion-MNIST consists of centered `28×28` grayscale silhouettes on dark backgrounds; complex real-world backgrounds or cluttered photos reduce accuracy unless cropped and brightness-inverted.
- **Class Ambiguity:** Visually similar upper-body classes (*Shirt* vs. *T-shirt/top*, *Pullover*, *Coat*) remain the hardest pairs, as seen in the Phase 8 confusion matrices.
- **Free-Tier Hosting:** Render free instances sleep after inactivity (~30–50s cold-start wake-up).

---

## 14. Future Scope
- Train on higher-resolution color apparel datasets (e.g., `96×96` or `224×224` RGB) using transfer learning (MobileNetV2 / EfficientNet).
- Add automatic foreground segmentation / background removal before preprocessing real-world photos.
- Support batch upload and confidence-threshold warnings for out-of-distribution images.

---

## 15. Conclusion
All 12 phases of the project were completed systematically with strict train/validation/test separation, reproducible scripts and notebooks, automated unit and integration testing (`55/55` passing), and a live public web application serving the optimized CNN.

---

## 16. References
1. Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. arXiv:1708.07747.
2. TensorFlow & Keras Documentation — https://www.tensorflow.org/ and https://keras.io/
3. Streamlit Documentation — https://docs.streamlit.io/
4. Render Documentation — https://render.com/docs
