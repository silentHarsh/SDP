# System Architecture — AI Fashion Image Classifier

> **Document Version:** 1.0  
> **Phase:** Phase 1 — Project Understanding and Planning  
> **Last Updated:** November 2026  

---

## 1. Architecture Overview

The system follows a **linear ML pipeline** — data flows from raw input to prediction without circular dependencies. The pipeline is split into two halves: **offline** (training time) and **online** (inference/serving time).

```
╔══════════════════════════════════════════════════════════════════════════╗
║                     OFFLINE PIPELINE (Training Time)                    ║
╠══════════════════════════════════════════════════════════════════════════╣
║                                                                          ║
║  [Fashion-MNIST Dataset]                                                 ║
║         │                                                                ║
║         ▼                                                                ║
║  [Data Loading & Splitting]                                              ║
║    • 60,000 train images                                                 ║
║    • 10,000 test images                                                  ║
║    • 10 class labels                                                     ║
║         │                                                                ║
║         ▼                                                                ║
║  [Exploratory Data Analysis]                                             ║
║    • Class distribution check                                            ║
║    • Sample image visualisation                                          ║
║    • Pixel intensity statistics                                          ║
║         │                                                                ║
║         ▼                                                                ║
║  [Data Preprocessing]                                                    ║
║    • Normalise pixel values (0–255 → 0.0–1.0)                           ║
║    • Reshape for DNN: (28,28) → (784,)                                  ║
║    • Reshape for CNN: (28,28) → (28,28,1)                               ║
║    • One-hot encode labels (optional)                                    ║
║         │                                                                ║
║         ▼                                                                ║
║  ┌──────────────────────────┐                                            ║
║  │  Model 1: DNN            │                                            ║
║  │  Input (784) → Dense →   │                                            ║
║  │  Dense → Dense →         │                                            ║
║  │  Softmax Output (10)     │                                            ║
║  └──────────────────────────┘                                            ║
║  ┌──────────────────────────┐                                            ║
║  │  Model 2: CNN            │                                            ║
║  │  Input (28,28,1) →       │                                            ║
║  │  Conv2D → MaxPool →      │                                            ║
║  │  Conv2D → MaxPool →      │                                            ║
║  │  Flatten → Dense →       │                                            ║
║  │  Softmax Output (10)     │                                            ║
║  └──────────────────────────┘                                            ║
║         │                                                                ║
║         ▼                                                                ║
║  [Model Training]                                                        ║
║    • Adam Optimizer                                                      ║
║    • Categorical Cross-Entropy Loss                                      ║
║    • Accuracy Metric                                                     ║
║    • Early Stopping & ModelCheckpoint callbacks                          ║
║         │                                                                ║
║         ▼                                                                ║
║  [Model Evaluation]                                                      ║
║    • Accuracy on test set                                                ║
║    • Confusion matrix                                                    ║
║    • Classification report (precision, recall, F1)                       ║
║    • Training history plots                                              ║
║         │                                                                ║
║         ▼                                                                ║
║  [Model Optimisation] (Phase 9)                                          ║
║    • Dropout regularisation                                              ║
║    • Batch Normalisation                                                 ║
║    • Learning rate scheduling                                            ║
║    • Data Augmentation                                                   ║
║         │                                                                ║
║         ▼                                                                ║
║  [Save Model]                                                            ║
║    • models/dnn_model.h5                                                 ║
║    • models/cnn_model.h5                                                 ║
╠══════════════════════════════════════════════════════════════════════════╣
║                     ONLINE PIPELINE (Inference/Serving Time)            ║
╠══════════════════════════════════════════════════════════════════════════╣
║                                                                          ║
║  [User Uploads Image via Streamlit UI]                                   ║
║         │                                                                ║
║         ▼                                                                ║
║  [Image Preprocessing (app/utils.py)]                                    ║
║    • Resize to 28×28                                                     ║
║    • Convert to grayscale                                                ║
║    • Normalise pixels                                                    ║
║    • Reshape for model input                                             ║
║         │                                                                ║
║         ▼                                                                ║
║  [Load Saved Model]                                                      ║
║    • tf.keras.models.load_model('models/cnn_model.h5')                  ║
║         │                                                                ║
║         ▼                                                                ║
║  [Run Inference]                                                         ║
║    • model.predict(preprocessed_image)                                  ║
║    • Returns probability vector of shape (1, 10)                        ║
║         │                                                                ║
║         ▼                                                                ║
║  [Post-processing]                                                       ║
║    • argmax → predicted class ID                                         ║
║    • Map ID → class name (e.g., 7 → "Sneaker")                          ║
║    • Extract confidence score                                            ║
║         │                                                                ║
║         ▼                                                                ║
║  [Display Results in Streamlit UI]                                       ║
║    • Predicted class name                                                ║
║    • Confidence percentage                                               ║
║    • Bar chart of all class probabilities                                ║
╚══════════════════════════════════════════════════════════════════════════╝
```

---

## 2. Component Descriptions

### 2.1 Data Layer

| Component | File | Responsibility |
|-----------|------|----------------|
| Raw Dataset | `data/raw/` | Original Fashion-MNIST binary files |
| Processed Data | `data/processed/` | Normalised numpy arrays |
| Data Loader | `src/data_loader.py` | Downloads and loads the dataset |
| Preprocessing | `src/preprocessing.py` | Normalisation and reshaping |

**Data flow:**  
`Fashion-MNIST (Keras API)` → `data_loader.py` → numpy arrays → `preprocessing.py` → model-ready tensors

---

### 2.2 Model Layer

| Component | File | Responsibility |
|-----------|------|----------------|
| DNN Architecture | `src/model_dnn.py` | Defines the Dense-layer model |
| CNN Architecture | `src/model_cnn.py` | Defines the Conv2D-layer model |
| Training Script | `src/train.py` | Orchestrates the training loop |
| Saved DNN | `models/dnn_model.h5` | Trained DNN weights + architecture |
| Saved CNN | `models/cnn_model.h5` | Trained CNN weights + architecture |

---

### 2.3 Evaluation Layer

| Component | File | Responsibility |
|-----------|------|----------------|
| Evaluation Script | `src/evaluate.py` | Loads model, runs on test set, plots results |
| Evaluation Notebook | `notebooks/05_evaluation.ipynb` | Interactive evaluation and visualisation |
| Reports | `reports/figures/` | Saved charts and confusion matrices |

---

### 2.4 Application Layer

| Component | File | Responsibility |
|-----------|------|----------------|
| Streamlit App | `app/app.py` | Main web application entry point |
| App Utilities | `app/utils.py` | Image preprocessing for inference |

---

### 2.5 Test Layer

| Component | File | Responsibility |
|-----------|------|----------------|
| Data Tests | `tests/test_data_loader.py` | Validates dataset shape and types |
| Preprocessing Tests | `tests/test_preprocessing.py` | Validates normalisation correctness |
| Model Tests | `tests/test_model.py` | Validates inference output shape |

---

## 3. DNN Architecture (Planned — Phase 6)

```
Input Layer:    784 neurons   (28×28 pixels, flattened)
Hidden Layer 1: 512 neurons   ReLU activation
Dropout:        20% drop rate (regularisation)
Hidden Layer 2: 256 neurons   ReLU activation
Dropout:        20% drop rate
Hidden Layer 3: 128 neurons   ReLU activation
Output Layer:   10 neurons    Softmax activation (one per class)

Total parameters: ~530,000 (approximate)
```

**Why ReLU?** It is simple, fast, and avoids the "vanishing gradient" problem that made early neural networks hard to train.

**Why Softmax?** It converts raw output scores into probabilities that add up to 1.0, making it easy to interpret confidence.

---

## 4. CNN Architecture (Planned — Phase 6)

```
Input Layer:       (28, 28, 1)   — 28×28 grayscale image
Conv2D Block 1:    32 filters, 3×3 kernel, ReLU
MaxPooling2D:      2×2 pool size → output (13, 13, 32)
Conv2D Block 2:    64 filters, 3×3 kernel, ReLU
MaxPooling2D:      2×2 pool size → output (5, 5, 64)
Flatten:           5×5×64 = 1600 neurons
Dense Layer:       128 neurons, ReLU
Dropout:           30% drop rate
Output Layer:      10 neurons, Softmax

Total parameters: ~200,000 (approximate)
```

**Why convolutions?** Convolutional layers detect local patterns (edges, textures, shapes) regardless of their position in the image. This "translation invariance" makes CNNs far more effective than DNNs for image tasks.

**Why MaxPooling?** It reduces the spatial dimensions of the feature maps, lowering computation and making the model more robust to small shifts in the image.

---

## 5. Technology Integration Diagram

```
┌─────────────┐    loads     ┌──────────────┐    feeds     ┌──────────────┐
│ Fashion-MNIST│ ─────────── │  data_loader │ ─────────── │ preprocessing│
│  (Keras API) │             │    .py       │             │    .py       │
└─────────────┘             └──────────────┘             └──────────────┘
                                                                 │
                                              ┌──────────────────┤
                                              │                  │
                                        ┌─────▼──────┐  ┌───────▼──────┐
                                        │ model_dnn  │  │  model_cnn   │
                                        │    .py     │  │    .py       │
                                        └─────┬──────┘  └───────┬──────┘
                                              │                  │
                                              └────────┬─────────┘
                                                       │
                                                 ┌─────▼──────┐
                                                 │  train.py  │
                                                 └─────┬──────┘
                                                       │
                                                 ┌─────▼──────┐
                                                 │evaluate.py │
                                                 └─────┬──────┘
                                                       │
                                               saves models
                                                       │
                                                 ┌─────▼──────┐
                                                 │  models/   │
                                                 │ *.h5 files │
                                                 └─────┬──────┘
                                                       │
                                                  loads at startup
                                                       │
                                        ┌──────────────▼──────────────┐
                                        │      Streamlit App           │
                                        │  app/app.py + app/utils.py  │
                                        │  (User-facing web interface) │
                                        └─────────────────────────────┘
```

---

## 6. Data Flow Summary

| Step | Input | Process | Output |
|------|-------|---------|--------|
| 1 | Fashion-MNIST API | Download & load | Train/test numpy arrays |
| 2 | Raw arrays | Normalise (÷255) | Float arrays [0.0, 1.0] |
| 3 | Normalised arrays | Reshape | Model-ready tensors |
| 4 | Training tensors | Forward pass, loss, backprop | Updated model weights |
| 5 | Test tensors | Inference | Predictions + probabilities |
| 6 | Predictions | Compare with labels | Accuracy, F1, confusion matrix |
| 7 | Trained model | Save to disk | `.h5` files |
| 8 | User image (via app) | Resize, normalise, reshape | Preprocessed tensor |
| 9 | Preprocessed tensor | Load model, predict | 10-class probability vector |
| 10 | Probability vector | Argmax + map | Class name + confidence |
