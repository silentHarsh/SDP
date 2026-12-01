# DNN (FashionMNIST_DNN) — Training Report (Phase 7)

> **Note:** All metrics below are **training and validation metrics** only. The 10,000 test images remain strictly untouched until Phase 8.

## Configuration
- **Architecture:** Input(784) -> Dense(512) -> Dropout(0.2) -> Dense(256) -> Dropout(0.2) -> Dense(128) -> Dense(10)
- **Max Epochs:** 20
- **Batch Size:** 128
- **Initial Learning Rate:** 0.001 (Adam)
- **Random Seed:** 42
- **Early Stopping:** No (ran all 20 epochs; best weights at epoch 20)

## Measured Results
| Metric | Value |
| :--- | :--- |
| **Epochs Completed** | 20 / 20 |
| **Best Epoch (min `val_loss`)** | 20 |
| **Best Validation Accuracy** | 89.65% |
| **Validation Accuracy at Best Loss** | 89.65% |
| **Best Validation Loss** | 0.3033 |
| **Final Training Accuracy** | 92.38% |
| **Final Training Loss** | 0.1966 |
| **Training Duration** | 143.97 seconds |
