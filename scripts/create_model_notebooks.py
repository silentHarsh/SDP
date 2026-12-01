"""
scripts/create_model_notebooks.py
Builds notebooks/03_model_dnn.ipynb and notebooks/04_model_cnn.ipynb
programmatically using nbformat.
"""

import os
import nbformat as nbf


def create_dnn_notebook():
    """Creates notebooks/03_model_dnn.ipynb with beginner-friendly explanations."""
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
"""# Phase 6: Deep Neural Network (DNN) Model Development
**Project:** AI Approach for Fashion Image Classification Using Neural Networks  
**Dataset:** Fashion-MNIST (10 Categories)  
**Module:** `src/model_dnn.py`

---

## 1. What Is a Deep Neural Network (DNN)?
A **Deep Neural Network (DNN)**—also called a **Multi-Layer Perceptron (MLP)**—is a stack of **fully connected (`Dense`) layers**.

Think of it like a team of reviewers:
- **Input Layer (`784` numbers):** Receives every flattened pixel of a $28 \\times 28$ clothing image.
- **Hidden Layer 1 (`512` neurons, ReLU):** Looks for simple pixel combinations (bright torso vs. dark background).
- **Dropout (`0.2`):** Randomly turns off 20% of neurons during training so the network doesn't memorize exact training images (like studying concepts instead of memorizing answers).
- **Hidden Layer 2 (`256` neurons, ReLU):** Combines simpler patterns into garment regions.
- **Hidden Layer 3 (`128` neurons, ReLU):** Refines high-level features before voting.
- **Output Layer (`10` neurons, Softmax):** Assigns a confidence probability to each of the 10 clothing categories, summing cleanly to `1.0`."""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 2. Import Libraries & Build the DNN Model
We import `build_dnn_model` and `verify_dnn_forward_pass` directly from `src/model_dnn.py`."""
        ),
        nbf.v4.new_code_cell(
"""import os
import sys
import numpy as np
import tensorflow as tf

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(".."))
from src.model_dnn import build_dnn_model, verify_dnn_forward_pass
from src.data_loader import LABEL_NAMES

print(f"TensorFlow Version: {tf.__version__}")
dnn_model = build_dnn_model()
dnn_model.summary()"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 3. Why ReLU, Dropout, Adam, and Sparse Categorical Cross-Entropy?
| Component | Choice | Beginner-Friendly Reason |
| :--- | :--- | :--- |
| **Hidden Activation** | `ReLU` | Returns `max(0, x)` — fast, simple, and prevents gradients from shrinking to zero in deeper layers. |
| **Regularization** | `Dropout(0.2)` | Randomly drops 20% of connections during training to prevent overfitting. |
| **Output Activation** | `Softmax` | Converts 10 raw scores into probabilities between `0` and `1` that add up to `100%`. |
| **Optimizer** | `Adam (lr=0.001)` | Automatically adjusts learning speed per weight for fast, steady convergence. |
| **Loss Function** | `sparse_categorical_crossentropy` | Measures prediction error directly against integer labels (`0` to `9`) from Phase 5. |"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 4. Verify Forward Pass (Without Training)
Before Phase 7 training, we verify that:
1. A single image `(1, 784)` produces output shape `(1, 10)`.
2. A batch `(32, 784)` produces output shape `(32, 10)`.
3. The 10 predicted probabilities sum to `1.0`."""
        ),
        nbf.v4.new_code_cell(
"""single_shape, single_sum = verify_dnn_forward_pass(dnn_model, batch_size=1)
batch_shape, batch_sum = verify_dnn_forward_pass(dnn_model, batch_size=32)

print(f"Single image forward pass -> shape: {single_shape}, prob sum: {single_sum:.6f}")
print(f"Batch (32) forward pass   -> shape: {batch_shape}, prob sum: {batch_sum:.6f}")
print(f"Total Trainable Params    -> {dnn_model.count_params():,}")"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 5. Inspect Sample Un-Trained Prediction on Preprocessed Data
If `data/processed/fashion_mnist_processed.npz` is available, we also verify compatibility with real preprocessed Fashion-MNIST tensors."""
        ),
        nbf.v4.new_code_cell(
"""npz_path = os.path.abspath(os.path.join("..", "data", "processed", "fashion_mnist_processed.npz"))
if os.path.exists(npz_path):
    with np.load(npz_path) as data:
        sample_x = data["x_train_dnn"][:5]
        sample_y = data["y_train"][:5]
    preds = dnn_model.predict(sample_x, verbose=0)
    print(f"Preprocessed batch shape: {sample_x.shape} -> Prediction shape: {preds.shape}")
    for i in range(5):
        pred_cls = int(np.argmax(preds[i]))
        conf = float(preds[i][pred_cls]) * 100
        print(f"  Sample {i}: True={LABEL_NAMES[int(sample_y[i])]:<12} | Untrained Pred={LABEL_NAMES[pred_cls]:<12} ({conf:.1f}%)")
else:
    print("Processed archive not found locally; synthetic verification already passed.")"""
        ),
    ]
    nb["cells"] = cells
    path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "notebooks", "03_model_dnn.ipynb"))
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Written: {path}")


def create_cnn_notebook():
    """Creates notebooks/04_model_cnn.ipynb with beginner-friendly explanations."""
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
"""# Phase 6: Convolutional Neural Network (CNN) Model Development
**Project:** AI Approach for Fashion Image Classification Using Neural Networks  
**Dataset:** Fashion-MNIST (10 Categories)  
**Module:** `src/model_cnn.py`

---

## 1. Why Build a CNN After the DNN?
In Phase 4 (EDA), we discovered that **T-shirt/top**, **Pullover**, **Coat**, and **Shirt** share nearly identical silhouettes. A flat DNN destroys 2D spatial layout by flattening $28 \\times 28$ into `784` separate numbers.

A **Convolutional Neural Network (CNN)** keeps the 2D image grid `(28, 28, 1)` intact and scans it with small sliding windows (**filters / kernels**):
1. **Conv2D Block 1 (`32` filters, $3 \\times 3$, ReLU):** Detects basic local features—edges, hems, straps, and corners—turning `(28, 28, 1)` into `(26, 26, 32)`.
2. **MaxPooling2D ($2 \\times 2$):** Shrinks feature maps in half to `(13, 13, 32)`, making detection slightly shift-tolerant and reducing computation.
3. **Conv2D Block 2 (`64` filters, $3 \\times 3$, ReLU):** Combines edges into garment parts—collars, sleeves, shoelaces, handles—producing `(11, 11, 64)`.
4. **MaxPooling2D ($2 \\times 2$):** Downsamples to `(5, 5, 64)`.
5. **Flatten:** Unrolls `(5, 5, 64)` into `1,600` spatial features.
6. **Dense (`128`, ReLU) + Dropout (`0.3`):** Combines spatial features while dropping 30% randomly during training to reduce overfitting.
7. **Output (`10`, Softmax):** Outputs probabilities across all 10 categories."""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 2. Import Libraries & Build the CNN Model"""
        ),
        nbf.v4.new_code_cell(
"""import os
import sys
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.abspath(".."))
from src.model_cnn import build_cnn_model, verify_cnn_forward_pass
from src.model_dnn import build_dnn_model
from src.data_loader import LABEL_NAMES

cnn_model = build_cnn_model()
cnn_model.summary()"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 3. DNN vs. CNN Architectural Comparison
Notice that even though the CNN preserves 2D spatial awareness, weight sharing in convolutional filters makes it **more parameter-efficient** than the 3-hidden-layer DNN!"""
        ),
        nbf.v4.new_code_cell(
"""dnn_model = build_dnn_model()
print(f"DNN Total Parameters : {dnn_model.count_params():,}")
print(f"CNN Total Parameters : {cnn_model.count_params():,}")
diff = dnn_model.count_params() - cnn_model.count_params()
print(f"Difference           : CNN uses {diff:,} fewer parameters while preserving 2D spatial structure!")"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 4. Verify Forward Pass (Without Training)
We verify single-image `(1, 28, 28, 1)` and batch `(32, 28, 28, 1)` forward passes."""
        ),
        nbf.v4.new_code_cell(
"""single_shape, single_sum = verify_cnn_forward_pass(cnn_model, batch_size=1)
batch_shape, batch_sum = verify_cnn_forward_pass(cnn_model, batch_size=32)

print(f"Single image forward pass -> shape: {single_shape}, prob sum: {single_sum:.6f}")
print(f"Batch (32) forward pass   -> shape: {batch_shape}, prob sum: {batch_sum:.6f}")"""
        ),
        nbf.v4.new_markdown_cell(
"""---
## 5. Compatibility Check with Preprocessed Phase 5 CNN Tensors"""
        ),
        nbf.v4.new_code_cell(
"""npz_path = os.path.abspath(os.path.join("..", "data", "processed", "fashion_mnist_processed.npz"))
if os.path.exists(npz_path):
    with np.load(npz_path) as data:
        sample_x = data["x_train_cnn"][:5]
        sample_y = data["y_train"][:5]
    preds = cnn_model.predict(sample_x, verbose=0)
    print(f"Preprocessed CNN batch shape: {sample_x.shape} -> Prediction shape: {preds.shape}")
    for i in range(5):
        pred_cls = int(np.argmax(preds[i]))
        conf = float(preds[i][pred_cls]) * 100
        print(f"  Sample {i}: True={LABEL_NAMES[int(sample_y[i])]:<12} | Untrained Pred={LABEL_NAMES[pred_cls]:<12} ({conf:.1f}%)")
else:
    print("Processed archive not found locally; synthetic verification already passed.")"""
        ),
    ]
    nb["cells"] = cells
    path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "notebooks", "04_model_cnn.ipynb"))
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Written: {path}")


if __name__ == "__main__":
    create_dnn_notebook()
    create_cnn_notebook()
