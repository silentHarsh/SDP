# Model Training Guide — Phase 7

> **Document Version:** 1.0  
> **Phase:** Phase 7 — Model Training  
> **Authors:** SDP Engineering Team (Ayush, Harsh, Kunal, Krishna)  
> **Last Updated:** December 2026  

---

## 1. What Does Model Training Mean?
When we built our DNN and CNN in Phase 6, their internal weights (parameters) were initialized to random numbers—meaning they could only guess randomly (~10% accuracy).

**Model training** is the process of showing the network thousands of labeled examples so it can automatically adjust its weights to minimize prediction errors:
1. **Forward Pass:** The model looks at a batch of clothing images and predicts probabilities for the 10 classes.
2. **Loss Calculation:** `sparse_categorical_crossentropy` measures how far the predictions are from the true labels (`0–9`).
3. **Backpropagation & Weight Update:** The `Adam` optimizer nudges every weight slightly in the direction that lowers the loss.

---

## 2. Training vs. Validation vs. Test Data (Preventing Data Leakage)

| Split | Size | Purpose | Touched in Phase 7? |
| :--- | :---: | :--- | :---: |
| **Training Set** | `54,000` | The model learns and updates its weights from these images. | ✅ Yes |
| **Validation Set** | `6,000` | Acts like a practice quiz after every epoch to check if the model is memorizing or genuinely generalizing. | ✅ Yes |
| **Test Set** | `10,000` | Final exam! Kept completely locked away until **Phase 8 (Model Evaluation)**. | ❌ **NO** |

> **Why keep the test set untouched?** If we tuned epochs, learning rate, or model checkpoints using the test set, the final exam score would be artificially inflated ("data leakage") and wouldn't reflect real-world performance.

---

## 3. Key Training Concepts Explained Simply

- **Epoch:** One complete pass through all `54,000` training images. With `--epochs 20`, the model can see the training dataset up to 20 times.
- **Batch Size (`128`):** Instead of updating weights after all 54,000 images at once (slow, high memory) or after 1 image (noisy), the model processes `128` images at a time (`422` batches per epoch).

### Training Callbacks (`src/training.py`)
1. **`EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`**  
   Watches validation loss. If it does not improve for 5 consecutive epochs, training stops early and automatically restores the best weights seen so far—saving time and preventing overfitting.
2. **`ModelCheckpoint(monitor="val_loss", save_best_only=True)`**  
   Saves a backup of the model (`models/checkpoints/dnn_best.keras` and `cnn_best.keras`) *only* when validation loss reaches a new best low.
3. **`ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6)`**  
   If validation loss stalls for 3 epochs, it halves the learning rate (smaller steps) so the optimizer can settle into a finer minimum.

---

## 4. How to Run Model Training

From the repository root with `.venv` active (or calling `.venv\Scripts\python.exe` directly):

```powershell
# Run full training for both DNN and CNN (default: 20 epochs, batch size 128, seed 42)
.\.venv\Scripts\python.exe scripts/train_models.py --epochs 20 --batch-size 128 --seed 42
```

To run interactively in JupyterLab:
```powershell
.\.venv\Scripts\python.exe -m jupyterlab notebooks/05_model_training.ipynb
```

To run the fast unit tests (`tests/test_training.py`):
```powershell
.\.venv\Scripts\python.exe -m unittest discover tests -v
```

---

## 5. Where Outputs Are Saved

| Artifact | Location | Tracked in Git? |
| :--- | :--- | :---: |
| **Best Checkpoints** | `models/checkpoints/dnn_best.keras`, `models/checkpoints/cnn_best.keras` | ❌ Ignored |
| **Final Saved Models** | `models/dnn_model.keras`, `models/cnn_model.keras` | ❌ Ignored |
| **Epoch-by-Epoch CSVs** | `reports/training/dnn_training_history.csv`, `cnn_training_history.csv` | ✅ Yes |
| **Accuracy & Loss Plots** | `reports/training/figures/dnn_accuracy.png`, `dnn_loss.png`, `cnn_accuracy.png`, `cnn_loss.png` | ✅ Yes |
| **Training Reports** | `reports/training/dnn_training_report.md`, `cnn_training_report.md`, `training_comparison.md` | ✅ Yes |

---

## 6. How to Read Accuracy & Loss Graphs

- **Healthy Learning:** Training and validation accuracy both climb while training and validation loss both fall together.
- **Overfitting Warning:** Training accuracy keeps climbing toward 99% while **validation loss starts rising** and validation accuracy flattens or drops—meaning the model is memorizing training images. `EarlyStopping` catches this automatically!
- **Underfitting Warning:** Both training and validation accuracy stay low and loss remains high—meaning the model needs more capacity or more epochs.
