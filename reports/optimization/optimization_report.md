# Phase 9 — CNN Model Optimization Report

> **Strict Methodology Notice:** All optimization experiments in Phase 9 were trained on the **54,000 training images** and evaluated strictly on the **6,000 validation images**. The **10,000 held-out test images** were previously evaluated in Phase 8 and were **deliberately excluded** from Phase 9 to prevent data leakage.

---

## 1. Baseline CNN Performance (Phase 6/7)
- **Architecture:** Phase 6 CNN (Conv32 -> MaxPool -> Conv64 -> MaxPool -> Dense128 -> Dropout0.3)
- **Trainable Parameters:** `225,034`
- **Best Validation Accuracy:** `92.10%`
- **Best Validation Loss:** `0.2284` (Epoch `14`)
- **Final Training Accuracy:** `95.85%`
- **Training Duration:** `438.04s`

---

## 2. Controlled Experiment Results (Validation Split Only)

| Candidate | BatchNorm | Dropout | Augmentation | Optimizer | LR | Best Val Acc | Best Val Loss | Best/Total Epochs | Duration |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cand_1_bn_drop03_adam_lr001` | True | 0.3 | False | ADAM | 0.001 | 91.52% | 0.2618 | 5/9 | 318.50s |
| `cand_2_bn_drop02_adam_lr001` | True | 0.2 | False | ADAM | 0.001 | 92.33% | 0.2627 | 8/12 | 431.52s |
| `cand_3_bn_drop04_adam_lr0005` | True | 0.4 | False | ADAM | 0.0005 | 92.47% | 0.2076 | 13/15 | 587.41s |
| `cand_4_bn_aug_drop03_adam_lr001` | True | 0.3 | True | ADAM | 0.001 | 92.20% | 0.2164 | 14/15 | 557.13s |
| `cand_5_bn_drop03_rmsprop_lr0005` | True | 0.3 | False | RMSPROP | 0.0005 | 92.30% | 0.2612 | 8/12 | 573.61s |
| `cand_6_bn_drop03_adam_lr0001` | True | 0.3 | False | ADAM | 0.0001 | 91.87% | 0.2266 | 13/15 | 638.05s |

---

## 3. Selected Optimized Model
- **Selected Candidate:** `cand_3_bn_drop04_adam_lr0005`
- **Configuration:** BatchNorm + ConvDrop(0.2) + Dropout(0.4) + Adam(lr=0.0005)
- **Trainable Parameters:** `422,314`
- **Best Validation Accuracy:** `92.47%`
- **Best Validation Loss:** `0.2076`
- **Train-Validation Accuracy Gap:** `+0.43%`
- **Selection Rationale:** Selected 'cand_3_bn_drop04_adam_lr0005' because it achieved the highest validation accuracy (92.47%) with best validation loss 0.2076 at epoch 13 and a train-val accuracy gap of +0.43%.
- **Baseline Comparison:** Yes — validation accuracy changed by `+0.37%` and validation loss changed by `-0.0208`.

---

## 4. Visualizations
- Best Optimized Accuracy Curve: [`figures/best_optimized_accuracy.png`](figures/best_optimized_accuracy.png)
- Best Optimized Loss Curve: [`figures/best_optimized_loss.png`](figures/best_optimized_loss.png)
- Candidate Validation Accuracy Comparison: [`figures/candidate_val_accuracy_comparison.png`](figures/candidate_val_accuracy_comparison.png)
- Candidate Validation Loss Comparison: [`figures/candidate_val_loss_comparison.png`](figures/candidate_val_loss_comparison.png)
- Baseline vs. Optimized Comparison: [`figures/baseline_vs_optimized_comparison.png`](figures/baseline_vs_optimized_comparison.png)

---

## 5. Limitations & Future Improvements
- **CPU Training Budget:** Experiments ran on CPU with `15` max epochs and `EarlyStopping(patience=4)` for practical runtime.
- **Future Directions:** Deeper 3-block CNNs, cosine-decay learning rate schedules, and learning-rate warmup could be explored in future iterations, followed by final held-out test evaluation in a dedicated post-optimization evaluation step.
