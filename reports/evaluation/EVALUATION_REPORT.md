# Phase 8 — Model Evaluation Report (Held-Out Test Set)

> **Important Distinction:** Every metric in this report is measured on the **10,000 held-out test images** that remained untouched throughout Phases 1–7.
> - **Training accuracy** measures fit on the 54,000 training images.
> - **Validation accuracy** guided Phase 7 callbacks on the 6,000 validation images.
> - **Test accuracy** (reported here) measures true generalization to completely unseen data.

---

## 1. Introduction
In Phase 8, we evaluate our two trained Fashion-MNIST models—the baseline Deep Neural Network (`FashionMNIST_DNN`) and the Convolutional Neural Network (`FashionMNIST_CNN`)—on the exact same 10,000-image test dataset without any retraining or hyperparameter tuning.

## 2. Purpose of Model Evaluation
Model evaluation answers three practical questions before moving toward optimization (Phase 9) and web deployment (Phase 10+):
1. How well does each model generalize to unseen clothing images?
2. Which specific clothing categories are easy vs. frequently confused?
3. How fast does each model run inference on CPU?

## 3. Dataset Description
- **Dataset:** Fashion-MNIST Test Split (Zalando Research)
- **Test Samples:** `10,000` grayscale images (`1,000` per class across 10 classes)
- **Resolution & Normalization:** `28 × 28`, normalized to `[0.0, 1.0]` (`float32`), integer labels `0–9` (`int64`)
- **DNN Test Input Shape:** `(10000, 784)`
- **CNN Test Input Shape:** `(10000, 28, 28, 1)`

## 4. Evaluation Methodology
- Loaded best-validation checkpoints saved during Phase 7 (`models\checkpoints\dnn_best.keras` and `models\checkpoints\cnn_best.keras`).
- Verified input shapes, output shapes `(None, 10)`, finite probabilities, and Softmax row sums (`~1.0`).
- Ran `model.evaluate()` for exact test loss and `model.predict()` (with warm-up excluded) for timed inference and Scikit-learn metrics.
- **Averaging Methods Explained:**
  - **Macro average** treats all 10 classes equally (simple mean across classes).
  - **Weighted average** weights each class by its support (`1,000` each here—so macro and weighted averages match closely on balanced Fashion-MNIST).

## 5. DNN Model Description
- **Architecture:** `Input(784) -> Dense(512, ReLU) -> Dropout(0.2) -> Dense(256, ReLU) -> Dropout(0.2) -> Dense(128, ReLU) -> Dense(10, Softmax)`
- **Checkpoint Evaluated:** `models\checkpoints\dnn_best.keras`
- **Phase 7 Reference:** Best Validation Accuracy `89.65%` (`20/20` epochs)

## 6. CNN Model Description
- **Architecture:** `Input(28, 28, 1) -> Conv2D(32, 3x3, ReLU) -> MaxPool(2x2) -> Conv2D(64, 3x3, ReLU) -> MaxPool(2x2) -> Flatten -> Dense(128, ReLU) -> Dropout(0.3) -> Dense(10, Softmax)`
- **Checkpoint Evaluated:** `models\checkpoints\cnn_best.keras`
- **Phase 7 Reference:** Best Validation Accuracy `92.10%` (`19/20` epochs, best weights restored from Epoch 14)

## 7. Evaluation Hardware & Software Configuration
- **OS:** `Windows 10 (AMD64)`
- **Python:** `3.10.11`
- **TensorFlow:** `2.21.0` | **NumPy:** `2.2.6`
- **Devices:** `1` CPU, `0` GPU

## 8. DNN Test Metrics
| Metric | Measured Value |
| :--- | :---: |
| **Test Accuracy** | `88.38%` |
| **Test Loss** | `0.3332` |
| **Macro Precision** | `88.69%` |
| **Weighted Precision** | `88.69%` |
| **Macro Recall** | `88.38%` |
| **Weighted Recall** | `88.38%` |
| **Macro F1-Score** | `88.45%` |
| **Weighted F1-Score** | `88.45%` |

## 9. CNN Test Metrics
| Metric | Measured Value |
| :--- | :---: |
| **Test Accuracy** | `91.82%` |
| **Test Loss** | `0.2589` |
| **Macro Precision** | `91.88%` |
| **Weighted Precision** | `91.88%` |
| **Macro Recall** | `91.82%` |
| **Weighted Recall** | `91.82%` |
| **Macro F1-Score** | `91.83%` |
| **Weighted F1-Score** | `91.83%` |

## 10. Per-Class Classification Reports

### 10.1 DNN Classification Report
| Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| T-shirt/top | 0.8893 | 0.7870 | 0.8350 | 1000 |
| Trouser | 0.9899 | 0.9780 | 0.9839 | 1000 |
| Pullover | 0.7870 | 0.8090 | 0.7978 | 1000 |
| Dress | 0.8828 | 0.9040 | 0.8933 | 1000 |
| Coat | 0.8006 | 0.7550 | 0.7771 | 1000 |
| Sandal | 0.9806 | 0.9620 | 0.9712 | 1000 |
| Shirt | 0.6708 | 0.7560 | 0.7109 | 1000 |
| Sneaker | 0.9149 | 0.9780 | 0.9454 | 1000 |
| Bag | 0.9721 | 0.9750 | 0.9735 | 1000 |
| Ankle boot | 0.9811 | 0.9340 | 0.9570 | 1000 |
| accuracy | 0.8838 | 0.8838 | 0.8838 | 10000 |
| macro avg | 0.8869 | 0.8838 | 0.8845 | 10000 |
| weighted avg | 0.8869 | 0.8838 | 0.8845 | 10000 |

### 10.2 CNN Classification Report
| Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| T-shirt/top | 0.8724 | 0.8680 | 0.8702 | 1000 |
| Trouser | 0.9969 | 0.9770 | 0.9869 | 1000 |
| Pullover | 0.8494 | 0.8910 | 0.8697 | 1000 |
| Dress | 0.9119 | 0.9310 | 0.9213 | 1000 |
| Coat | 0.9110 | 0.8390 | 0.8735 | 1000 |
| Sandal | 0.9782 | 0.9850 | 0.9816 | 1000 |
| Shirt | 0.7642 | 0.7780 | 0.7711 | 1000 |
| Sneaker | 0.9640 | 0.9630 | 0.9635 | 1000 |
| Bag | 0.9733 | 0.9840 | 0.9786 | 1000 |
| Ankle boot | 0.9670 | 0.9660 | 0.9665 | 1000 |
| accuracy | 0.9182 | 0.9182 | 0.9182 | 10000 |
| macro avg | 0.9188 | 0.9182 | 0.9183 | 10000 |
| weighted avg | 0.9188 | 0.9182 | 0.9183 | 10000 |

## 11. Confusion Matrix Observations
- **Visualizations:**
  - DNN: [`figures/dnn_confusion_matrix.png`](figures/dnn_confusion_matrix.png) (and normalized [`figures/dnn_confusion_matrix_normalized.png`](figures/dnn_confusion_matrix_normalized.png))
  - CNN: [`figures/cnn_confusion_matrix.png`](figures/cnn_confusion_matrix.png) (and normalized [`figures/cnn_confusion_matrix_normalized.png`](figures/cnn_confusion_matrix_normalized.png))
- **How to Read:** Diagonal cells show correct predictions; off-diagonal cells show confusions where a garment from the row's true class was predicted as the column's class.
- **Top DNN Confused Pairs:**
  - True **T-shirt/top** predicted as **Shirt**: `151` times
  - True **Coat** predicted as **Pullover**: `111` times
  - True **Coat** predicted as **Shirt**: `101` times
  - True **Pullover** predicted as **Coat**: `86` times
  - True **Pullover** predicted as **Shirt**: `84` times
- **Top CNN Confused Pairs:**
  - True **Shirt** predicted as **T-shirt/top**: `93` times
  - True **T-shirt/top** predicted as **Shirt**: `87` times
  - True **Coat** predicted as **Pullover**: `62` times
  - True **Coat** predicted as **Shirt**: `60` times
  - True **Shirt** predicted as **Pullover**: `57` times

## 12. Misclassified Image Analysis
- **Visualizations:** [`figures/dnn_misclassified.png`](figures/dnn_misclassified.png) & [`figures/cnn_misclassified.png`](figures/cnn_misclassified.png)
- **Mistake Breakdown (Confident Mistakes `>= 70%` vs. Uncertain Predictions `< 70%`):**
  - **DNN:** `1,162` total errors (`485` high-confidence mistakes, `677` uncertain predictions; mean error confidence `67.67%`).
  - **CNN:** `818` total errors (`462` high-confidence mistakes, `356` uncertain predictions; mean error confidence `74.26%`).
- **Why Confusion Occurs:** At `28 × 28` grayscale resolution, **Shirt**, **T-shirt/top**, **Pullover**, and **Coat** share nearly identical outer silhouettes; fine button or collar cues are sometimes blurred.

## 13. Inference-Time Comparison (10,000 Test Images, Warm-Up Excluded)
| Metric | DNN | CNN |
| :--- | :---: | :---: |
| **Total Inference Time** | `0.643s` | `1.769s` |
| **Average Time per Image** | `0.0643 ms` | `0.1769 ms` |
| **Throughput (Images / sec)** | `15,550.9` | `5,651.7` |

## 14. DNN vs. CNN Overall Comparison
- **Comparison Charts:**
  - [`figures/dnn_vs_cnn_accuracy.png`](figures/dnn_vs_cnn_accuracy.png)
  - [`figures/dnn_vs_cnn_precision.png`](figures/dnn_vs_cnn_precision.png)
  - [`figures/dnn_vs_cnn_recall.png`](figures/dnn_vs_cnn_recall.png)
  - [`figures/dnn_vs_cnn_f1.png`](figures/dnn_vs_cnn_f1.png)
  - [`figures/dnn_vs_cnn_inference_time.png`](figures/dnn_vs_cnn_inference_time.png)
- **Summary:** CNN (`FashionMNIST_CNN`) leads in test accuracy by `3.44%` (`91.82%` CNN vs. `88.38%` DNN) while using `342,400` fewer trainable parameters.

## 15. Strengths and Weaknesses
- **DNN Strengths:** Extremely fast CPU inference (`0.0643 ms/image`) and strong performance on distinct silhouettes like **Trouser** and **Bag**.
- **DNN Weaknesses:** Flattening destroys 2D spatial neighborhoods, leading to higher error rates on upper-body apparel (**Shirt**).
- **CNN Strengths:** Preserves 2D geometry with shared 3×3 filters, delivering higher test accuracy and lower test loss with fewer parameters.
- **CNN Weaknesses:** Slightly slower CPU inference than the flat DNN due to convolution operations, and still shows residual confusion between **Shirt** and **T-shirt/top** / **Pullover**.

## 16. Limitations
- Neither model is perfect (`100%` accuracy is unrealistic on `28 × 28` grayscale thumbnails where even human labelers sometimes confuse shirts and tops).
- Models were evaluated on clean, centered Fashion-MNIST images; real-world user photos (Phase 10) will require careful resizing, grayscale conversion, and background handling.

## 17. Final Conclusion
On the untouched 10,000-image Fashion-MNIST test set, **CNN (`FashionMNIST_CNN`)** outperformed the baseline across accuracy (`91.82%` vs. `88.38%`), test loss (`0.2589` vs. `0.3332`), macro F1 (`91.83%` vs. `88.45%`), and parameter efficiency. In **Phase 9 (Model Optimization)**, we can target the remaining upper-body confusion using Batch Normalization, tuning, and data augmentation.
