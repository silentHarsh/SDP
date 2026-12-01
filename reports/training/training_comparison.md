# Phase 7 — DNN vs. CNN Training Comparison Report

> **Important:** All metrics in this report are measured on the **54,000 training** and **6,000 validation** splits. The **10,000 test images** were not accessed during Phase 7 and remain strictly reserved for Phase 8 evaluation.

---

## 1. Project Introduction
This project classifies Fashion-MNIST garment images into 10 categories using neural networks. In Phase 7, we independently trained our two Phase 6 architectures—a baseline Deep Neural Network (DNN) and a Convolutional Neural Network (CNN)—and recorded their learning behavior on the validation split.

## 2. Dataset & Train/Validation Split
- **Dataset:** Fashion-MNIST (10 classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot)
- **Training Split:** `54,000` images (90% stratified, `seed=42`, normalized `[0.0, 1.0]` `float32`)
- **Validation Split:** `6,000` images (10% stratified, `seed=42`, normalized `[0.0, 1.0]` `float32`)
- **Test Split:** `10,000` images — **completely untouched** in Phase 7

## 3. Architecture Summaries
- **DNN (`FashionMNIST_DNN`):** `Input(784) -> Dense(512, ReLU) -> Dropout(0.2) -> Dense(256, ReLU) -> Dropout(0.2) -> Dense(128, ReLU) -> Dense(10, Softmax)` (`567,434` parameters)
- **CNN (`FashionMNIST_CNN`):** `Input(28, 28, 1) -> Conv2D(32, 3x3, ReLU) -> MaxPooling2D(2x2) -> Conv2D(64, 3x3, ReLU) -> MaxPooling2D(2x2) -> Flatten -> Dense(128, ReLU) -> Dropout(0.3) -> Dense(10, Softmax)` (`225,034` parameters)

## 4. Training Configuration
- **Max Epochs:** `20`
- **Batch Size:** `128`
- **Optimizer:** `Adam (learning_rate=0.001)`
- **Loss Function:** `sparse_categorical_crossentropy`
- **Random Seed:** `42`
- **Callbacks:**
  - `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`
  - `ModelCheckpoint(monitor="val_loss", save_best_only=True)`
  - `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6)`

## 5. Measured Training & Validation Results

| Metric | DNN (`FashionMNIST_DNN`) | CNN (`FashionMNIST_CNN`) |
| :--- | :---: | :---: |
| **Trainable Parameters** | `567,434` | `225,034` |
| **Epochs Completed** | `20 / 20` | `19 / 20` |
| **Best Epoch (min `val_loss`)** | `20` | `14` |
| **Best Validation Accuracy** | `89.65%` | `92.10%` |
| **Best Validation Loss** | `0.3033` | `0.2284` |
| **Final Training Accuracy** | `92.38%` | `95.85%` |
| **Final Training Loss** | `0.1966` | `0.1144` |
| **Training Duration** | `143.97s` | `438.04s` |

## 6. Observations from Training Curves
- **Visualizations:**
  - DNN Accuracy: [`figures/dnn_accuracy.png`](figures/dnn_accuracy.png) | DNN Loss: [`figures/dnn_loss.png`](figures/dnn_loss.png)
  - CNN Accuracy: [`figures/cnn_accuracy.png`](figures/cnn_accuracy.png) | CNN Loss: [`figures/cnn_loss.png`](figures/cnn_loss.png)
- **Validation Performance Comparison:** On the 6,000-image validation split, the CNN achieved `92.10%` vs. `89.65%` for the DNN (a `+2.45%` validation accuracy difference), while using `342,400` fewer parameters.
- **Overfitting / Underfitting Check:** The train-minus-best-validation accuracy gap is `+2.73%` for the DNN and `+3.75%` for the CNN. `Dropout`, `EarlyStopping`, and `ReduceLROnPlateau` kept validation loss controlled without runaway divergence.

## 7. Limitations & Next Steps
- **Preliminary Nature:** Validation metrics indicate strong learning, but **final model comparison and generalization claims must wait for Phase 8**, where both saved models will be evaluated on the untouched 10,000-image test set (confusion matrices, per-class precision/recall/F1).
- **Next Phase (Phase 8):** Run full test-set evaluation on `models/dnn_model.keras` and `models/cnn_model.keras`.
