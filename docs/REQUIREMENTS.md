# Project Requirements — AI Fashion Image Classifier

> **Document Version:** 1.0  
> **Phase:** Phase 1 — Project Understanding and Planning  
> **Last Updated:** November 2026  

---

## 1. Functional Requirements

Functional requirements describe **what the system must do**.

### 1.1 Data Requirements
| ID | Requirement |
|----|-------------|
| FR-D1 | The system shall load the Fashion-MNIST dataset using the Keras built-in API. |
| FR-D2 | The system shall split the data into training (60,000) and test (10,000) sets. |
| FR-D3 | The system shall validate the shape and data type of loaded arrays. |
| FR-D4 | The system shall normalise pixel values from [0, 255] to [0.0, 1.0]. |
| FR-D5 | The system shall reshape images appropriately for DNN (784,) and CNN (28,28,1). |

### 1.2 EDA Requirements
| ID | Requirement |
|----|-------------|
| FR-E1 | The system shall produce a class distribution bar chart. |
| FR-E2 | The system shall display sample images for each class. |
| FR-E3 | The system shall compute and display pixel intensity statistics. |

### 1.3 Model Requirements
| ID | Requirement |
|----|-------------|
| FR-M1 | The system shall implement a DNN model with at least 3 hidden layers. |
| FR-M2 | The system shall implement a CNN model with at least 2 convolutional blocks. |
| FR-M3 | Both models shall use Softmax activation on the output layer (10 neurons). |
| FR-M4 | Both models shall be compiled with Adam optimiser and categorical cross-entropy loss. |
| FR-M5 | The system shall save trained models to `models/` as `.h5` files. |
| FR-M6 | The system shall load a saved model for inference without retraining. |

### 1.4 Training Requirements
| ID | Requirement |
|----|-------------|
| FR-T1 | The training script shall train for a configurable number of epochs (default: 20). |
| FR-T2 | The training script shall display training and validation accuracy/loss per epoch. |
| FR-T3 | The system shall use EarlyStopping to prevent overfitting. |
| FR-T4 | The system shall save the best model checkpoint during training. |

### 1.5 Evaluation Requirements
| ID | Requirement |
|----|-------------|
| FR-V1 | The system shall compute classification accuracy on the test set. |
| FR-V2 | The system shall generate a confusion matrix. |
| FR-V3 | The system shall produce a classification report (precision, recall, F1-score per class). |
| FR-V4 | The system shall plot training history (accuracy and loss curves). |

### 1.6 Application Requirements
| ID | Requirement |
|----|-------------|
| FR-A1 | The Streamlit app shall allow a user to upload an image. |
| FR-A2 | The app shall display the uploaded image. |
| FR-A3 | The app shall run the uploaded image through the trained model. |
| FR-A4 | The app shall display the predicted class name and confidence score. |
| FR-A5 | The app shall display a bar chart of confidence for all 10 classes. |
| FR-A6 | The app shall load the saved model once at startup (not on every prediction). |

---

## 2. Non-Functional Requirements

Non-functional requirements describe **how well the system must perform**.

| ID | Category | Requirement |
|----|----------|-------------|
| NFR-1 | Accuracy | CNN model shall achieve ≥ 90% accuracy on the test set. |
| NFR-2 | Accuracy | DNN model shall achieve ≥ 87% accuracy on the test set. |
| NFR-3 | Performance | Model inference for a single image shall complete in < 2 seconds. |
| NFR-4 | Usability | The Streamlit app shall be operable without programming knowledge. |
| NFR-5 | Reliability | The system shall handle invalid image uploads with a clear error message. |
| NFR-6 | Maintainability | All Python modules shall have docstrings and inline comments. |
| NFR-7 | Maintainability | Code shall follow PEP 8 style guidelines. |
| NFR-8 | Portability | The project shall run on Windows, macOS, and Linux with the same environment. |
| NFR-9 | Security | No model weights, dataset files > 50 MB shall be committed to Git. |
| NFR-10 | Reproducibility | A fixed random seed shall be set for all stochastic operations. |
| NFR-11 | Testability | At least one unit test shall exist for each major module. |

---

## 3. Hardware Requirements

### Minimum (Training)
| Component | Specification |
|-----------|--------------|
| CPU | Intel i5 / AMD Ryzen 5 (4 cores, 2.0 GHz+) |
| RAM | 8 GB |
| Storage | 10 GB free disk space |
| GPU | Not required (CPU training is feasible for Fashion-MNIST) |

### Recommended (Faster Training)
| Component | Specification |
|-----------|--------------|
| CPU | Intel i7 / AMD Ryzen 7 (8 cores) |
| RAM | 16 GB |
| Storage | 20 GB free SSD space |
| GPU | NVIDIA GPU with CUDA support (optional, for 3–5× speedup) |

### For Inference / Running the App
| Component | Specification |
|-----------|--------------|
| CPU | Any modern dual-core |
| RAM | 4 GB |
| Storage | 5 GB free |
| Internet | Required for initial dataset download (Fashion-MNIST is ~30 MB) |

---

## 4. Software Requirements

### Operating System
- Windows 10/11 (64-bit) ✅
- Ubuntu 20.04+ ✅
- macOS 12+ ✅

### Core Software
| Software | Version | Purpose |
|----------|---------|---------|
| Python | 3.10 or 3.11 | Primary programming language |
| pip | Latest | Python package manager |
| Git | 2.40+ | Version control |
| VS Code | Latest | Code editor |
| Jupyter Notebook | Via JupyterLab or classic | Interactive development |

### Python Libraries
| Library | Version | Purpose |
|---------|---------|---------|
| tensorflow | 2.13+ | Neural network framework |
| keras | Bundled with TF | High-level model API |
| numpy | 1.24+ | Numerical array operations |
| pandas | 2.0+ | Data manipulation (EDA) |
| matplotlib | 3.7+ | Plotting and visualisation |
| seaborn | 0.12+ | Statistical visualisation |
| scikit-learn | 1.3+ | Evaluation metrics, utilities |
| streamlit | 1.28+ | Web application framework |
| pillow | 10.0+ | Image loading and manipulation |

> **Full dependency list:** See `requirements.txt` (created in Phase 2)

---

## 5. User Requirements

These describe what the **end users** of the system need.

### User Type 1: Student / Developer (Internal)
- Needs to understand and modify the codebase.
- Needs clear documentation and comments.
- Needs Jupyter notebooks for interactive experimentation.
- Needs to reproduce training results reliably.

### User Type 2: Evaluator / Professor (Viewer)
- Needs to see the working application.
- Needs to understand the architecture and methodology.
- Does not need to train models from scratch.
- Needs to see performance metrics clearly displayed.

### User Type 3: General Public (App User)
- Needs a simple, intuitive interface.
- Has no programming knowledge.
- Needs clear instructions on the app page.
- Needs immediate, easy-to-understand results.

---

## 6. Expected Outputs

### Phase 3 Output
- Fashion-MNIST dataset loaded and verified (shape, type, class balance).

### Phase 4 Output
- EDA notebook with class distribution, sample images, pixel statistics.

### Phase 5 Output
- Normalised arrays saved as `.npy` files in `data/processed/`.

### Phase 6 Output
- DNN model definition in `src/model_dnn.py`.
- CNN model definition in `src/model_cnn.py`.
- Architecture summary (number of parameters).

### Phase 7 Output
- Trained DNN: `models/dnn_model.h5` (accuracy ≥ 87%).
- Trained CNN: `models/cnn_model.h5` (accuracy ≥ 90%).
- Training history plots saved to `reports/figures/`.

### Phase 8 Output
- Confusion matrices for both models.
- Classification reports.
- Accuracy/loss curves.

### Phase 9 Output
- Optimised CNN with dropout, batch normalisation, and augmentation.
- Improved accuracy (target ≥ 92%).

### Phase 10 Output
- Working Streamlit application (`app/app.py`).
- Real-time prediction with confidence display.

### Phase 11 Output
- All unit tests passing (≥ 90% test coverage for critical functions).

### Phase 12 Output
- Final documentation.
- Deployment-ready application.
- Complete GitHub repository.

---

## 7. Constraints

| Constraint | Description |
|------------|-------------|
| Time | Academic semester deadline — all phases must complete within the semester. |
| Budget | Zero budget — only free and open-source tools are used. |
| Data | Only Fashion-MNIST — no external fashion image datasets. |
| Computing | Consumer laptops — no cloud GPU budget. |
| Team | 4 students, part-time (alongside other coursework). |
| Scope | No deployment to cloud (Phase 12 targets local deployment). |
