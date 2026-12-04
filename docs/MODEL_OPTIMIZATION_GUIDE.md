# Model Optimization Guide — Phase 9

> **Document Version:** 1.0  
> **Phase:** Phase 9 — Model Optimization  
> **Authors:** SDP Engineering Team (Ayush, Harsh, Kunal, Krishna)  
> **Last Updated:** December 2026  

---

## 1. Why Model Optimization?
In Phase 7, our baseline 2-block CNN (`FashionMNIST_CNN`) achieved **92.10% validation accuracy** and **0.2284 validation loss** on the 6,000 validation images (with 95.85% training accuracy). In Phase 9, we systematically explore whether architectural and training improvements can boost validation performance and generalization **without** touching the held-out test set.

---

## 2. Strict Data Isolation Rule (Why Validation Data Only?)
| Split | Size | Purpose | Accessed in Phase 9? |
| :--- | :---: | :--- | :---: |
| **Training Set** | `54,000` | Learns model weights (and receives optional augmentation). | ✅ Yes |
| **Validation Set** | `6,000` | Selects the best candidate hyperparameters and architecture. | ✅ Yes |
| **Test Set** | `10,000` | Previously evaluated in Phase 8; kept locked to prevent data leakage. | ❌ **NO** |

Using test accuracy to choose hyperparameters would leak test-set information into model design and produce over-optimistic estimates.

---

## 3. Optimization Techniques Explained Simply

### A. Batch Normalization (`BatchNormalization`)
- **What it does:** Normalizes layer activations across each mini-batch so they have zero mean and unit variance, then applies learned scale and shift parameters.
- **Why it helps:** Keeps signals in a healthy numerical range between layers, stabilizing gradients and allowing faster, smoother convergence.

### B. Dropout Optimization (`0.2`, `0.3`, `0.4`)
- **What it does:** Randomly zeroes a fraction of neuron activations during training so the network cannot rely on memorizing single pixels or neurons.
- **Why we test multiple values:** Too little dropout (`0.2`) may leave slight overfitting; too much (`0.4` + conv dropout) may underfit a 28×28 image.

### C. Modest Training-Only Data Augmentation
- **What it does:** Applies small random rotations (`±3%` of $2\pi$, ~`±11°`) and small translations (`±5%`, ~`±1.4` pixels) **only during training batches**.
- **Why modest:** Large rotations (like flipping a coat upside down) or heavy distortions could change the appearance of clothing categories. Validation images are **never** augmented, and the saved `.npz` dataset is **never** modified.

### D. Learning Rate & Optimizer Comparison
- **Learning Rates (`0.001`, `0.0005`, `0.0001`):** Controls step size during gradient descent, paired with `ReduceLROnPlateau` to halve the step size when validation loss plateaus.
- **Optimizers (`Adam` vs `RMSprop`):** Compares Adam (momentum + adaptive per-weight scaling) against RMSprop (adaptive per-weight scaling).

---

## 4. How to Run Phase 9 Optimization

```powershell
# Run all 6 controlled optimization experiments (validation-only)
.\.venv\Scripts\python.exe scripts/optimize_models.py --epochs 15 --batch-size 128 --seed 42

# Run Phase 9 unit tests
.\.venv\Scripts\python.exe -m unittest tests/test_optimization.py -v

# Run full project test suite
.\.venv\Scripts\python.exe -m unittest discover tests -v
```

---

## 5. Generated Artifacts
- **Best Optimized Checkpoint:** `models/checkpoints/cnn_optimized_best.keras` (excluded from Git)
- **Final Optimized Model:** `models/cnn_optimized_model.keras` (excluded from Git)
- **Comparison Table:** `reports/optimization/optimization_comparison.csv`
- **Best Hyperparameters:** `reports/optimization/best_hyperparameters.json`
- **Training Histories:** `reports/optimization/histories/*.csv`
- **Report & Figures:** `reports/optimization/optimization_report.md` and `reports/optimization/figures/*.png`
