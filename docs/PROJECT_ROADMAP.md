# Project Roadmap — AI Fashion Image Classifier

> **Document Version:** 1.0  
> **Phase:** Phase 1 — Project Understanding and Planning  
> **Last Updated:** November 2026  

---

## Overview

This project is divided into **12 phases** that build upon each other progressively. Each phase has clear objectives, tasks, expected outputs, and completion criteria.

```
Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5 → Phase 6
  ↓
Phase 7 → Phase 8 → Phase 9 → Phase 10 → Phase 11 → Phase 12
```

**Golden Rule:** Never start Phase N+1 until Phase N is fully complete and committed to GitHub.

---

## Phase 1: Project Understanding and Planning ✅

**Duration:** 1–2 days  
**Status:** ✅ Completed  
**Commit:** `docs: complete project planning and architecture`

### Objectives
- Understand the problem domain (fashion image classification).
- Define the full scope of the project.
- Set up the project repository and structure.
- Create all planning documentation.

### Tasks
- [x] Inspect the existing repository.
- [x] Set up Git repository and connect to GitHub.
- [x] Create project directory structure.
- [x] Write `README.md`.
- [x] Write `AGENTS.md` (persistent AI instructions).
- [x] Write `docs/PROJECT_OVERVIEW.md`.
- [x] Write `docs/REQUIREMENTS.md`.
- [x] Write `docs/SYSTEM_ARCHITECTURE.md`.
- [x] Write `docs/PROJECT_ROADMAP.md`.
- [x] Write `docs/PHASE_TRACKER.md`.
- [x] Write `.gitignore`.
- [x] Commit and push to GitHub.

### Expected Output
- Full project documentation.
- Professional repository structure.
- Clear architecture and roadmap.

### Completion Criteria
- All documentation files created and readable.
- Repository successfully pushed to `https://github.com/silentHarsh/SDP`.
- Team understands the project plan.

---

## Phase 2: Environment and Technology Setup

**Duration:** 1–2 days  
**Status:** 🔲 Pending  
**Commit:** `setup: configure development environment`

### Objectives
- Set up a Python virtual environment.
- Install all required libraries.
- Verify the environment with a quick sanity check.

### Tasks
- [ ] Create Python virtual environment (`venv`).
- [ ] Create `requirements.txt` with all dependencies and pinned versions.
- [ ] Install all packages from `requirements.txt`.
- [ ] Verify TensorFlow installation (CPU/GPU detection).
- [ ] Verify Streamlit runs correctly.
- [ ] Create `setup_check.py` — a script that imports all libraries and prints version info.
- [ ] Run `setup_check.py` and verify no errors.
- [ ] Commit and push.

### Expected Output
- Working virtual environment.
- `requirements.txt` file.
- `setup_check.py` passing with all versions printed.

### Completion Criteria
- `python setup_check.py` runs without errors.
- TensorFlow can build a simple model and run a forward pass.
- Streamlit can display a "Hello World" page.

### Key Libraries to Install
```
tensorflow==2.13.0
numpy==1.24.3
pandas==2.0.3
matplotlib==3.7.2
seaborn==0.12.2
scikit-learn==1.3.0
streamlit==1.28.0
pillow==10.0.0
jupyterlab==4.0.5
```

---

## Phase 3: Dataset Collection and Initial Exploration

**Duration:** 1 day  
**Status:** 🔲 Pending  
**Commit:** `data: add Fashion-MNIST dataset pipeline`

### Objectives
- Load the Fashion-MNIST dataset programmatically.
- Understand its structure.
- Validate the data before any processing.

### Tasks
- [ ] Create `src/data_loader.py` — module to download and load Fashion-MNIST.
- [ ] Verify train/test split (60,000 / 10,000).
- [ ] Verify image shape: `(28, 28)` for each image.
- [ ] Verify pixel value range: `[0, 255]` uint8.
- [ ] Verify class label range: `[0, 9]`.
- [ ] Check class balance: each class should have ~6,000 training samples.
- [ ] Save a sample grid image to `reports/figures/sample_images.png`.
- [ ] Write `tests/test_data_loader.py` and run all tests.
- [ ] Commit and push.

### Expected Output
- `src/data_loader.py` loading data correctly.
- Validation output showing data properties.
- `reports/figures/sample_images.png` showing all 10 classes.
- All data loader tests passing.

### Completion Criteria
- `test_data_loader.py` passes with 0 failures.
- Class distribution is confirmed as balanced.
- No missing or corrupted data.

---

## Phase 4: Exploratory Data Analysis (EDA)

**Duration:** 2–3 days  
**Status:** 🔲 Pending  
**Commit:** `eda: add exploratory data analysis notebooks`

### Objectives
- Visually explore the dataset to build intuition.
- Identify potential challenges (similar classes, noisy images).
- Generate statistical summaries.

### Tasks
- [ ] Create `notebooks/01_EDA.ipynb`.
- [ ] Plot class distribution (bar chart).
- [ ] Display 5 sample images from each class.
- [ ] Compute mean and standard deviation of pixel values per class.
- [ ] Plot pixel intensity histogram (overall and per class).
- [ ] Display average images for each class (mean image per class).
- [ ] Identify confusable class pairs (e.g., Shirt vs T-shirt).
- [ ] Save all figures to `reports/figures/`.
- [ ] Write a markdown summary of findings in the notebook.
- [ ] Commit and push.

### Expected Output
- `notebooks/01_EDA.ipynb` with all visualisations and analysis.
- Saved figures in `reports/figures/eda_*.png`.
- Written insight: which classes are hard to distinguish and why.

### Completion Criteria
- Notebook runs from top to bottom without errors.
- At least 6 distinct visualisations produced.
- Class distribution confirmed as balanced.
- Confusable classes identified and documented.

---

## Phase 5: Data Preprocessing

**Duration:** 1–2 days  
**Status:** 🔲 Pending  
**Commit:** `data: add preprocessing pipeline`

### Objectives
- Transform raw data into model-ready format.
- Build a reusable preprocessing pipeline.

### Tasks
- [ ] Create `src/preprocessing.py` with functions:
  - `normalise(X)` — divides by 255.0
  - `reshape_for_dnn(X)` — flattens (28,28) → (784,)
  - `reshape_for_cnn(X)` — adds channel dim (28,28) → (28,28,1)
  - `one_hot_encode(y, num_classes=10)` — converts labels to one-hot
- [ ] Create `notebooks/02_preprocessing.ipynb` demonstrating each step.
- [ ] Save preprocessed arrays to `data/processed/` as `.npy` files.
- [ ] Write `tests/test_preprocessing.py` and run all tests.
- [ ] Verify that normalised values are in [0.0, 1.0].
- [ ] Verify that reshaping preserves all information.
- [ ] Commit and push.

### Expected Output
- `src/preprocessing.py` module.
- `data/processed/` with normalised numpy arrays.
- All preprocessing tests passing.

### Completion Criteria
- Pixel values confirmed in [0.0, 1.0] after normalisation.
- DNN input shape: `(60000, 784)`.
- CNN input shape: `(60000, 28, 28, 1)`.
- All `test_preprocessing.py` tests pass.

---

## Phase 6: Model Development

**Duration:** 3–4 days  
**Status:** 🔲 Pending  
**Commit:** `feat: implement DNN and CNN model architectures`

### Objectives
- Design and implement two neural network architectures.
- Understand the difference between DNN and CNN approaches.

### Tasks
- [ ] Create `src/model_dnn.py`:
  - Function `build_dnn_model(input_shape, num_classes)`.
  - Architecture: Input → Dense(512, ReLU) → Dropout → Dense(256, ReLU) → Dropout → Dense(128, ReLU) → Dense(10, Softmax).
  - Print model summary.
- [ ] Create `src/model_cnn.py`:
  - Function `build_cnn_model(input_shape, num_classes)`.
  - Architecture: Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(128) → Dropout → Dense(10, Softmax).
  - Print model summary.
- [ ] Create `notebooks/03_model_dnn.ipynb` — interactive DNN definition and test.
- [ ] Create `notebooks/04_model_cnn.ipynb` — interactive CNN definition and test.
- [ ] Run a single forward pass with random data to verify output shapes.
- [ ] Commit and push.

### Expected Output
- `src/model_dnn.py` with correct architecture.
- `src/model_cnn.py` with correct architecture.
- DNN output shape: `(batch_size, 10)`.
- CNN output shape: `(batch_size, 10)`.

### Completion Criteria
- Both models compile without error.
- Forward pass produces output of shape `(1, 10)` for a single image.
- Model summaries printed showing parameter counts.

---

## Phase 7: Model Training

**Duration:** 2–3 days  
**Status:** 🔲 Pending  
**Commit:** `feat: add model training pipeline and saved models`

### Objectives
- Train both models on the Fashion-MNIST training set.
- Use callbacks to improve training quality and prevent overfitting.
- Save trained models.

### Tasks
- [ ] Create `src/train.py`:
  - Loads preprocessed data.
  - Builds model (DNN or CNN, selectable by argument).
  - Trains with callbacks: `EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`.
  - Saves trained model to `models/`.
  - Saves training history to `reports/`.
- [ ] Train DNN model (target ≥ 87% test accuracy).
- [ ] Train CNN model (target ≥ 90% test accuracy).
- [ ] Plot and save training/validation accuracy and loss curves.
- [ ] Verify saved model can be loaded and run inference.
- [ ] Commit and push (excluding `.h5` files > 50 MB via `.gitignore`).

### Expected Output
- `src/train.py` training script.
- `models/dnn_model.h5` (or excluded via `.gitignore` with note).
- `models/cnn_model.h5`.
- Training history plots in `reports/figures/`.

### Completion Criteria
- DNN achieves ≥ 87% test accuracy.
- CNN achieves ≥ 90% test accuracy.
- Both models load correctly from `.h5` files.
- Training history plots saved.

---

## Phase 8: Model Evaluation

**Duration:** 2 days  
**Status:** 🔲 Pending  
**Commit:** `feat: add model evaluation and performance metrics`

### Objectives
- Thoroughly evaluate model performance.
- Understand where the model succeeds and where it fails.

### Tasks
- [ ] Create `src/evaluate.py`:
  - Loads saved model.
  - Runs inference on test set.
  - Computes accuracy, precision, recall, F1-score.
  - Plots confusion matrix using Seaborn heatmap.
  - Plots per-class accuracy.
  - Shows misclassified examples.
- [ ] Create `notebooks/05_evaluation.ipynb` with full evaluation walkthrough.
- [ ] Save all evaluation figures to `reports/figures/`.
- [ ] Write a brief analysis: which classes have lowest accuracy and why?
- [ ] Commit and push.

### Expected Output
- `src/evaluate.py` evaluation script.
- Confusion matrices for both models.
- Classification reports.
- Analysis of misclassifications.

### Completion Criteria
- Evaluation completes without errors.
- Confusion matrix clearly shows confusable class pairs.
- Written analysis identifies improvement opportunities.

---

## Phase 9: Model Optimisation

**Duration:** 2–3 days  
**Status:** 🔲 Pending  
**Commit:** `feat: add model optimization and hyperparameter tuning`

### Objectives
- Improve CNN accuracy through regularisation and augmentation.
- Understand the effect of hyperparameter choices.

### Tasks
- [ ] Add Dropout layers to reduce overfitting.
- [ ] Add Batch Normalisation layers.
- [ ] Implement Data Augmentation (flips, zoom, shifts).
- [ ] Tune learning rate using `ReduceLROnPlateau`.
- [ ] Compare optimised model against baseline CNN.
- [ ] Retrain and save optimised model as `models/cnn_optimised.h5`.
- [ ] Document all hyperparameter choices and their effect.
- [ ] Commit and push.

### Expected Output
- Optimised CNN model with ≥ 92% test accuracy.
- Comparison table: baseline vs. optimised model.
- Saved optimised model file.

### Completion Criteria
- Optimised model achieves ≥ 92% test accuracy.
- Overfitting (train-val accuracy gap) is visibly reduced.
- All changes documented.

---

## Phase 10: Frontend and Backend Development

**Duration:** 3–4 days  
**Status:** 🔲 Pending  
**Commit:** `feat: add Streamlit frontend application`

### Objectives
- Build a user-facing web application for fashion image classification.

### Tasks
- [ ] Create `app/utils.py`:
  - `preprocess_image(uploaded_file)` — resize, grayscale, normalise.
  - `load_model(model_path)` — loads and caches the Keras model.
  - `predict(model, image)` — returns class name and confidence.
- [ ] Create `app/app.py`:
  - Page title and description.
  - Image upload widget.
  - Display uploaded image.
  - Run prediction.
  - Show predicted class and confidence score.
  - Show confidence bar chart for all 10 classes.
  - Add model performance dashboard (accuracy, confusion matrix).
  - Add sidebar with project information.
- [ ] Test the app locally by uploading test images.
- [ ] Verify handling of non-grayscale images (auto-convert).
- [ ] Verify error handling for invalid uploads.
- [ ] Commit and push.

### Expected Output
- Working Streamlit app `app/app.py`.
- App correctly predicts Fashion-MNIST-style images.
- Professional-looking UI.

### Completion Criteria
- App starts with `streamlit run app/app.py` without errors.
- Image upload → prediction works for all 10 classes.
- Error messages shown for invalid inputs.

---

## Phase 11: Integration and Testing

**Duration:** 2 days  
**Status:** 🔲 Pending  
**Commit:** `test: add integration tests and validation`

### Objectives
- Ensure all components work together correctly.
- Build a test suite for the critical pipeline components.

### Tasks
- [ ] Write `tests/test_data_loader.py` (verify dataset loading).
- [ ] Write `tests/test_preprocessing.py` (verify normalisation and reshaping).
- [ ] Write `tests/test_model.py` (verify inference output shape and type).
- [ ] Run all tests: `python -m pytest tests/ -v`.
- [ ] Fix any failing tests.
- [ ] Perform end-to-end test: load data → preprocess → predict with saved model.
- [ ] Test the Streamlit app with 5 different images.
- [ ] Update all documentation to reflect the final implementation.
- [ ] Commit and push.

### Expected Output
- All unit tests passing.
- End-to-end test successful.
- Streamlit app manually tested and verified.

### Completion Criteria
- `pytest tests/ -v` shows 0 failures.
- End-to-end pipeline produces correct predictions.

---

## Phase 12: Deployment and Documentation ✅

**Duration:** 2–3 days
**Status:** ✅ Completed
**Commit:** `docs: finalize phase 12 deployment and project documentation`

### Objectives
- Prepare the project for final submission and demonstration.
- Ensure all documentation is complete and professional.

### Tasks
- [ ] Final review of all code (remove debug prints, clean up).
- [ ] Update `README.md` with final project status, demo instructions, results.
- [ ] Create final project report (PDF export from notebooks, optional).
- [ ] Confirm all 12 phases are marked complete in `docs/PHASE_TRACKER.md`.
- [ ] Tag the final release: `git tag v1.0.0 -m "Final academic submission"`.
- [ ] Push the tag to GitHub.
- [ ] Optionally deploy to Streamlit Community Cloud (free).
- [ ] Run final demo for the team and verify everything works.
- [ ] Commit and push final version.

### Expected Output
- Complete, professional GitHub repository.
- Fully working Streamlit application (local and/or deployed).
- All documentation up to date.
- Final Git tag `v1.0.0` on GitHub.

### Completion Criteria
- Repository is clean, professional, and complete.
- Application runs with `streamlit run app/app.py`.
- All tests pass.
- All 12 phases marked complete in `PHASE_TRACKER.md`.

---

## Summary Timeline

| Phase | Duration | Cumulative |
|-------|----------|------------|
| Phase 1: Planning | 1–2 days | Day 2 |
| Phase 2: Setup | 1–2 days | Day 4 |
| Phase 3: Dataset | 1 day | Day 5 |
| Phase 4: EDA | 2–3 days | Day 8 |
| Phase 5: Preprocessing | 1–2 days | Day 10 |
| Phase 6: Model Design | 3–4 days | Day 14 |
| Phase 7: Training | 2–3 days | Day 17 |
| Phase 8: Evaluation | 2 days | Day 19 |
| Phase 9: Optimisation | 2–3 days | Day 22 |
| Phase 10: Frontend | 3–4 days | Day 26 |
| Phase 11: Testing | 2 days | Day 28 |
| Phase 12: Deployment | 2–3 days | Day 31 |

**Total: approximately 4–5 weeks (part-time)**

> Actual duration depends on team availability and learning pace. The roadmap is a guide, not a strict deadline.
