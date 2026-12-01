# Data Preprocessing Guide — Fashion-MNIST

> **Document Version:** 1.0  
> **Phase:** Phase 5 — Data Preprocessing  
> **Authors:** SDP Engineering Team (Ayush, Harsh, Kunal, Krishna)  
> **Last Updated:** November 2026  

---

## 1. Why Data Preprocessing is Required

Raw image datasets cannot be directly fed into neural networks without mathematical preparation. In Fashion-MNIST, images arrive as unsigned 8-bit integers (`uint8`) with values from $0$ to $255$. 

If unnormalized:
1. **Gradient Instabilities:** Large input values produce enormous activation outputs, leading to exploding gradients or saturated non-linearities (e.g. dying ReLUs or flattened sigmoids).
2. **Optimization Inefficiency:** Backpropagation oscillates wildly when gradient vectors are scaled by large input magnitudes.
3. **Weight Regularization Distortion:** Weight decay ($L_2$ regularization) penalizes weights disproportionately if features are not on a standardized zero-centered scale.

---

## 2. Mathematical Normalization

Pixel intensities are scaled linearly into single-precision 32-bit floats:

$$\mathbf{X}_{\text{normalized}} = \frac{\mathbf{X}_{\text{raw}}}{255.0}$$

- **Range:** Maps $[0, 255] \to [0.0, 1.0]$.
- **Background Anchor:** Zero background pixels remain exactly `0.0`.
- **Dtype Selection:** `float32` provides optimal computational throughput on modern CPUs and GPUs while halving memory footprint compared to `float64`.

---

## 3. Training, Validation & Test Partitioning Strategy

### 3.1 Strict Test Set Isolation
> **Core Principle:** The test set of 10,000 images is kept **100% untouched** and is never involved in normalization statistics, hyperparameter tuning, model checkpointing, or architecture selection. It remains completely unseen until Phase 8 (Model Evaluation).

### 3.2 Stratified Training / Validation Split
The original 60,000 training images are divided into:
- **Training Set (90%):** 54,000 images (exactly 5,400 images per class)
- **Validation Set (10%):** 6,000 images (exactly 600 images per class)

**Why Stratification?**  
Fashion-MNIST is uniform across its 10 classes. Stratified sampling guarantees that neither the training nor validation set develops an artificial class bias.

**Why Random Seed 42?**  
Using a fixed pseudo-random seed ensures that every team member, evaluator, and CI test runner gets the exact same training and validation samples.

---

## 4. Input Reshaping: DNN vs. CNN

Neural network architectures expect inputs reflecting their mathematical assumptions:

```
Raw Grayscale Images: (N, 28, 28)
       │
       ├──► Reshaped for DNN: (N, 784)
       │    • 28 x 28 = 784 1D feature vector
       │    • Fed into fully-connected Dense layers
       │
       └──► Reshaped for CNN: (N, 28, 28, 1)
            • Height=28, Width=28, Channels=1
            • Preserves 2D spatial locality for Conv2D receptive fields
```

| Model Family | Target Input Shape | Rationale |
| :--- | :--- | :--- |
| **DNN (Dense Neural Network)** | `(batch_size, 784)` | Dense layers compute vector-matrix products $\mathbf{x}\mathbf{W} + \mathbf{b}$ and require 1D flattened feature arrays. |
| **CNN (Convolutional Network)** | `(batch_size, 28, 28, 1)` | 2D convolutions slide $3 \times 3$ kernels across height and width to extract translation-invariant spatial patterns (collars, soles, straps). |

---

## 5. Label Representation: Sparse Categorical vs. One-Hot

Labels are formatted as 1D arrays of integer values from `0` to `9` with `int64` data type.

- **Choice:** Sparse integer categorical labels paired with `sparse_categorical_crossentropy` loss.
- **Benefits:**
  - Saves $10\times$ memory compared to one-hot encoding matrices (`(N,)` vs `(N, 10)`).
  - Faster batch index slicing during loss evaluation.
  - Trivial mapping directly to class names via `LABEL_NAMES[label_id]`.

---

## 6. How to Run the Preprocessing Pipeline

### 6.1 Programmatic Execution (Python Script)
To generate the preprocessed dataset:
```powershell
.\.venv\Scripts\python src/preprocessing.py
```
This automatically produces `data/processed/fashion_mnist_processed.npz` containing all 9 preprocessed arrays.

### 6.2 Interactive Walkthrough (Jupyter Notebook)
Launch JupyterLab and open the interactive notebook:
```powershell
.\.venv\Scripts\python -m jupyterlab notebooks/02_preprocessing.ipynb
```

### 6.3 Automated Unit Testing
Run the complete unit test suite:
```powershell
.\.venv\Scripts\python -m unittest discover tests -v
```

---

## 7. How to Load Processed Data in Phase 6 & Later

In upcoming model building scripts (`src/model_dnn.py`, `src/model_cnn.py`, `src/train.py`):

```python
from src.preprocessing import load_processed_data

# Load all 9 arrays in a single call
dataset = load_processed_data("data/processed/fashion_mnist_processed.npz")

# For DNN:
x_train_dnn = dataset["x_train_dnn"]  # (54000, 784)
x_val_dnn   = dataset["x_val_dnn"]    # (6000, 784)
x_test_dnn  = dataset["x_test_dnn"]   # (10000, 784)

# For CNN:
x_train_cnn = dataset["x_train_cnn"]  # (54000, 28, 28, 1)
x_val_cnn   = dataset["x_val_cnn"]    # (6000, 28, 28, 1)
x_test_cnn  = dataset["x_test_cnn"]   # (10000, 28, 28, 1)

# Labels:
y_train = dataset["y_train"]          # (54000,)
y_val   = dataset["y_val"]            # (6000,)
y_test  = dataset["y_test"]           # (10000,)
```
