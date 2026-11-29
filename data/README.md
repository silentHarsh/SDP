# Data Directory — Fashion-MNIST Storage & Architecture

This directory is designated for data-handling structures in the **AI Approach for Fashion Image Classification Using Neural Networks** project.

## Directory Structure

```text
data/
├── README.md               # This documentation file (tracked in Git)
├── raw/                    # Raw local dataset dumps or cached downloads (ignored)
└── processed/              # Normalized, reshaped arrays generated in Phase 5 (ignored)
```

## Dataset Access & Reproducibility Policy

1. **No Large Binaries in Git:**  
   In compliance with repository hygiene rules and GitHub file limits, large binary archives (`*.gz`, `*.idx`, `*.ubyte`, `*.npy`) are **strictly excluded** from version control via `.gitignore`.

2. **Automated Fetching:**  
   The dataset is retrieved on-demand via the project's data loader:
   ```python
   from src.data_loader import load_raw_fashion_mnist
   (x_train, y_train), (x_test, y_test) = load_raw_fashion_mnist()
   ```

3. **Local Cache Location:**  
   By default, TensorFlow caches the dataset files to the user's home cache:  
   `~/.keras/datasets/fashion-mnist/`

4. **Detailed Information:**  
   Refer to [`docs/DATASET_INFORMATION.md`](../docs/DATASET_INFORMATION.md) for full taxonomy, citations, and structural specifications.
