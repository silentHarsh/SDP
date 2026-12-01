# Model Architectures Guide — DNN & CNN (Phase 6)

> **Document Version:** 1.0  
> **Phase:** Phase 6 — Model Development  
> **Authors:** SDP Engineering Team (Ayush, Harsh, Kunal, Krishna)  
> **Last Updated:** December 2026  

---

## 1. Progressive Design Philosophy: DNN First, CNN Second

In this project, we design and compare **two** neural network families on Fashion-MNIST:
1. **Deep Neural Network (DNN / Multi-Layer Perceptron)** — [`src/model_dnn.py`](../src/model_dnn.py)
2. **Convolutional Neural Network (CNN)** — [`src/model_cnn.py`](../src/model_cnn.py)

Building the DNN first establishes a clean baseline and teaches how dense layers, activations, dropout, and optimizers work. Building the CNN next solves the key limitation discovered during Phase 4 EDA: upper-body garments (*T-shirt/top*, *Pullover*, *Coat*, *Shirt*) differ in small local details (collars, buttons, lapels) that get scrambled when a 2D image is flattened into a 1D list of pixels.

---

## 2. Model 1: Deep Neural Network (`FashionMNIST_DNN`)

### 2.1 Architecture Summary
```text
Input (784,)
  └─► Dense(512, activation="relu")    [401,920 params]
  └─► Dropout(0.2)                     [0 params]
  └─► Dense(256, activation="relu")    [131,328 params]
  └─► Dropout(0.2)                     [0 params]
  └─► Dense(128, activation="relu")    [32,896 params]
  └─► Dense(10, activation="softmax")  [1,290 params]
--------------------------------------------------------
Total Trainable Parameters: 567,434 (~2.16 MB)
```

### 2.2 How It Works (Beginner-Friendly Explanation)
- **Flattening (`784` inputs):** Unrolls the $28 \times 28$ image row by row into 784 numbers between `0.0` and `1.0`.
- **Funnel of Dense Layers (`512 -> 256 -> 128`):** Gradually compresses pixel information into compact feature representations.
- **ReLU Activation ($\max(0, x)$):** Keeps positive signals active and sets negative values to zero—fast to compute and avoids vanishing gradients.
- **Dropout (`0.2`):** Randomly disables 20% of neurons on each training batch so the network learns general patterns rather than memorizing specific training images.
- **Softmax Output (`10` neurons):** Turns 10 raw scores into class probabilities that add up to `1.0` (100%).

---

## 3. Model 2: Convolutional Neural Network (`FashionMNIST_CNN`)

### 3.1 Architecture Summary
```text
Input (28, 28, 1)
  └─► Conv2D(32, 3x3, activation="relu") -> (26, 26, 32)   [320 params]
  └─► MaxPooling2D(2x2)                  -> (13, 13, 32)   [0 params]
  └─► Conv2D(64, 3x3, activation="relu") -> (11, 11, 64)   [18,496 params]
  └─► MaxPooling2D(2x2)                  -> (5, 5, 64)     [0 params]
  └─► Flatten()                          -> (1600,)        [0 params]
  └─► Dense(128, activation="relu")      -> (128,)         [204,928 params]
  └─► Dropout(0.3)                       -> (128,)         [0 params]
  └─► Dense(10, activation="softmax")    -> (10,)          [1,290 params]
-------------------------------------------------------------------------
Total Trainable Parameters: 225,034 (~879.04 KB)
```

### 3.2 How It Works (Beginner-Friendly Explanation)
- **Conv2D Filters:** Imagine sliding a $3 \times 3$ magnifying glass across the image to spot edges, straps, cuffs, or collars. Because the same filter slides everywhere (**weight sharing**), the CNN uses **60% fewer parameters** than the DNN (`225,034` vs `567,434`) while understanding 2D geometry!
- **MaxPooling2D (`2x2`):** Keeps only the strongest feature in each $2 \times 2$ patch, cutting image height/width in half and making predictions resilient to small shifts in garment placement.
- **Classifier Head (`Flatten -> Dense(128) -> Dropout(0.3) -> Dense(10)`):** Combines the extracted spatial features to vote on the final clothing category.

---

## 4. Compilation Settings (Both Models)

| Setting | Value | Why We Chose It |
| :--- | :--- | :--- |
| **Optimizer** | `Adam (learning_rate=0.001)` | Adaptive per-weight learning rates; reliable default for image tasks. |
| **Loss Function** | `sparse_categorical_crossentropy` | Matches our integer labels (`0–9`, `int64`) from Phase 5 without needing one-hot encoding. |
| **Metrics** | `["accuracy"]` | Directly interpretable fraction of correctly classified fashion items. |

---

## 5. How to Run & Verify (Without Training)

```powershell
# Inspect DNN architecture and run forward pass
.\.venv\Scripts\python.exe src/model_dnn.py

# Inspect CNN architecture and run forward pass
.\.venv\Scripts\python.exe src/model_cnn.py

# Run all unit tests (Data Loader + Preprocessing + Model Architectures)
.\.venv\Scripts\python.exe -m unittest discover tests -v
```
