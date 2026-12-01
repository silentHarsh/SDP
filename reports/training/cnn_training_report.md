# CNN (FashionMNIST_CNN) — Training Report (Phase 7)

> **Note:** All metrics below are **training and validation metrics** only. The 10,000 test images remain strictly untouched until Phase 8.

## Configuration
- **Architecture:** Input(28,28,1) -> Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool -> Flatten -> Dense(128) -> Dropout(0.3) -> Dense(10)
- **Max Epochs:** 20
- **Batch Size:** 128
- **Initial Learning Rate:** 0.001 (Adam)
- **Random Seed:** 42
- **Early Stopping:** Yes (stopped at epoch 19/20; best weights restored from epoch 14)

## Measured Results
| Metric | Value |
| :--- | :--- |
| **Epochs Completed** | 19 / 20 |
| **Best Epoch (min `val_loss`)** | 14 |
| **Best Validation Accuracy** | 92.10% |
| **Validation Accuracy at Best Loss** | 91.60% |
| **Best Validation Loss** | 0.2284 |
| **Final Training Accuracy** | 95.85% |
| **Final Training Loss** | 0.1144 |
| **Training Duration** | 438.04 seconds |
