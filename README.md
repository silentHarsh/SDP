# 🧥 AI Approach for Fashion Image Classification Using Neural Networks

<div align="center">

![Fashion MNIST](https://img.shields.io/badge/Dataset-Fashion--MNIST-blue?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10+-green?style=for-the-badge&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange?style=for-the-badge&logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red?style=for-the-badge&logo=streamlit)
![Phase](https://img.shields.io/badge/Phase-12%20Completed%20(100%25)-brightgreen?style=for-the-badge)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://sdp-zqku.onrender.com)

**An academic AI/ML project classifying fashion items into 10 categories using Deep Neural Networks and CNNs.**

🌐 **Live Web App:** **[https://sdp-zqku.onrender.com](https://sdp-zqku.onrender.com)** — Anyone can open and use the hosted Fashion AI application directly in a browser without cloning the repository or installing dependencies.

</div>

---

## 👥 Team

| Name | USN | Role |
|------|-----|------|
| Ayush Anjan Choudhary | 1DS25AI018 | Model Development & Training |
| Harsh Kumawat | 1DS25AI038 | Architecture & Integration |
| Kunal Kumar Singh | 1DS25AI051 | Data Processing & EDA |
| Krishna Arora | 1DS25AI050 | Frontend & Deployment |

**Institution:** Dayananda Sagar University  
**Programme:** B.E. – Artificial Intelligence & Machine Learning  
**Academic Year:** 2025–2026  

---

## 🤝 Contributors

| Contributor | GitHub | Key Contributions |
|-------------|--------|-------------------|
| **Ayush Anjan Choudhary** | [@ayush35099-cloud](https://github.com/ayush35099-cloud) | Model development & training (DNN/CNN), Phase 9/10 integration, Render deployment configuration & troubleshooting (`aa88dea`), and documentation |
| **Harsh Kumawat** | — | Architecture, Phase 9 model optimization, & repository integration |
| **Kunal Kumar Singh** | — | Data processing & Exploratory Data Analysis (EDA) |
| **Krishna Arora** | — | Frontend & deployment planning |

---

## 🌐 Live Application (Render)

The Fashion AI web application is live and publicly accessible at:

- **Live URL:** [https://sdp-zqku.onrender.com](https://sdp-zqku.onrender.com)

### How to Use the Live App
1. Open [https://sdp-zqku.onrender.com](https://sdp-zqku.onrender.com) in any modern browser (no local setup required).
2. Upload a clothing or accessory image (`PNG`, `JPG`, `JPEG`, or `WEBP`) or select a sample image from the built-in 10-class Fashion-MNIST gallery.
3. Optionally toggle **Invert image brightness** in the sidebar if your uploaded photo has a dark garment on a bright white background.
4. View the original vs. preprocessed `28×28` grayscale preview, **Top-1** predicted category & confidence, **Top-3** ranked predictions, the **10-class probability bar chart**, and the **Phase 8 Evaluation Dashboard**.

> **Note (Render Free-Tier Cold Start):** Because the app is hosted on Render's free tier, the service may spin down after inactivity. The first request after idle time can take ~30–50 seconds while the container wakes up and loads TensorFlow and `cnn_optimized_best.keras`.

---

## 📌 Project Overview

This project uses **Deep Neural Networks (DNN)** and **Convolutional Neural Networks (CNN)** to automatically classify fashion images into 10 distinct clothing and accessory categories. It is built on the **Fashion-MNIST** dataset — a modern benchmark for image classification tasks.

### 🎯 Real-World Applications
- **Smart Retail** – Automated product tagging in physical stores
- **E-Commerce** – Intelligent product search and recommendation engines

---

## ✨ Main Features
- **Interactive Image Upload:** Supports `PNG`, `JPG`, `JPEG`, and `WEBP` uploads with safe in-memory decoding, size limits, and clear error handling.
- **Built-In Sample Gallery:** 10-class Fashion-MNIST sample selector for instant one-click testing, plus a `Clear / Reset Selection` button.
- **Automated Preprocessing:** Converts RGB/RGBA/grayscale inputs to `28×28` grayscale `[0.0, 1.0]` `float32` tensors with an opt-in brightness inversion toggle.
- **Model Selection:** Prioritizes the Phase 9 optimized CNN (`cnn_optimized_best.keras`) alongside local baseline CNN and DNN models.
- **Prediction & Explainability:** Displays Top-1 predicted category, confidence score, Top-3 ranked predictions, and a 10-class probability bar chart.
- **Evaluation & Architecture Tabs:** Includes a `Phase 8 Evaluation Dashboard` (test metrics, confusion matrices, per-class reports) and an `About & Architecture` overview.

---

## 🧠 Model Information & Verified Results

### Final Deployed Model (`cnn_optimized_best.keras`)
- **Architecture (`CNN_cand_3_bn_drop04_adam_lr0005`):** 2-block CNN (`Conv2D(32, same) → BatchNorm → ReLU → MaxPool → Dropout(0.2)` + `Conv2D(64, same) → BatchNorm → ReLU → MaxPool → Dropout(0.2)` + `Flatten → Dense(128) → BatchNorm → ReLU → Dropout(0.4) → Dense(10, Softmax)`)
- **Input / Output:** `(28, 28, 1)` grayscale `[0.0, 1.0]` `float32` → `10` class probabilities (`422,314` trainable parameters)
- **Optimizer & Schedule:** `Adam(learning_rate=0.0005)` with `EarlyStopping` and `ReduceLROnPlateau`

### Verified Metrics (Train / Validation / Held-Out Test Kept Separate)
| Phase & Split | Model | Train Acc | Val Acc | Val Loss | Test Acc | Test Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Phase 7–8 (Baseline)** | `FashionMNIST_DNN` | 92.38% | 89.65% | 0.3033 | 88.38% | 0.3332 |
| **Phase 7–8 (Baseline)** | `FashionMNIST_CNN` | 95.85% | 92.10% | 0.2284 | 91.82% | 0.2589 |
| **Phase 9 (Validation-Only)** | `CNN_cand_3_bn_drop04_adam_lr0005` | 92.90% | **92.47%** | **0.2076** | — *(excluded)* | — *(excluded)* |

- **Phase 11 Integration & Performance:** `55/55` unit and integration tests passing (`python scripts/run_phase11_tests.py`); local CPU latency: `785.06 ms` model load (cached), `1.47 ms` preprocessing, `18.77 ms` mean inference.

---

## 👗 Fashion Categories (10 Classes)

| ID | Label | ID | Label |
|----|-------|----|-------|
| 0 | T-shirt / Top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle Boot |

---

## 📁 Project Structure

```
SDP/
│
├── README.md                    ← Main project documentation & quick start
├── AGENTS.md                    ← AI agent instructions & permanent rules
├── requirements.txt             ← Pinned Python dependencies (local dev & training)
├── requirements-render.txt      ← Minimal runtime dependencies for Render deployment
├── render.yaml                  ← Render Blueprint deployment configuration
├── .python-version              ← Pinned Python 3.11.11 runtime for Render
├── setup_check.py               ← Automated environment & model sanity check
├── .gitignore                   ← Git ignore rules
│
├── data/
│   ├── README.md                ← Data storage policies & instructions
│   ├── raw/                     ← Local raw data placeholder (ignored by Git)
│   └── processed/
│       └── README.md            ← Processed arrays docs & regeneration guide
│
├── notebooks/
│   ├── 01_EDA.ipynb             ← Exploratory Data Analysis (Phase 4)
│   ├── 02_preprocessing.ipynb   ← Data Preprocessing (Phase 5)
│   ├── 03_model_dnn.ipynb       ← DNN Model Development (Phase 6)
│   ├── 04_model_cnn.ipynb       ← CNN Model Development (Phase 6)
│   ├── 05_model_training.ipynb  ← Model Training & Curves (Phase 7)
│   ├── 06_model_evaluation.ipynb ← Model Evaluation on Test Set (Phase 8)
│   └── 07_model_optimization.ipynb ← CNN Hyperparameter Optimization (Phase 9)
│
├── src/
│   ├── data_loader.py           ← Dataset loading & integrity verification (Phase 3)
│   ├── preprocessing.py         ← Data preprocessing pipeline (Phase 5)
│   ├── model_dnn.py             ← DNN architecture (Phase 6)
│   ├── model_cnn.py             ← CNN architecture (Phase 6)
│   ├── model_cnn_optimized.py   ← Optimized CNN architecture (Phase 9)
│   ├── training.py              ← Training pipeline & callbacks (Phase 7)
│   ├── evaluation.py            ← Test-set evaluation & visualization utilities (Phase 8)
│   └── optimization.py          ← Validation-only optimization & selection (Phase 9)
│
├── scripts/
│   ├── inspect_dataset.py             ← Standalone dataset inspection tool
│   ├── generate_eda_figures.py        ← EDA visualization generation pipeline
│   ├── create_eda_notebook.py         ← Programmatic EDA notebook builder
│   ├── create_preprocessing_notebook.py ← Preprocessing notebook builder
│   ├── create_model_notebooks.py      ← DNN & CNN model notebooks builder
│   ├── create_training_notebook.py    ← Model training notebook builder
│   ├── create_evaluation_notebook.py  ← Model evaluation notebook builder
│   ├── create_optimization_notebook.py ← Optimization notebook builder (Phase 9)
│   ├── train_models.py                ← Full DNN & CNN training CLI (Phase 7)
│   ├── evaluate_models.py             ← Full DNN & CNN test evaluation CLI (Phase 8)
│   ├── optimize_models.py             ← CNN optimization CLI (Phase 9)
│   └── run_phase11_tests.py           ← Full test & latency benchmark runner (Phase 11)
│
├── models/
│   └── checkpoints/
│       └── cnn_optimized_best.keras   ← Tracked Phase 9 optimized CNN for Render (4.89 MB)
│
├── app/
│   ├── README.md                ← Planned Streamlit web interface architecture
│   ├── streamlit_smoketest.py   ← Environment verification smoke test (Phase 2)
│   ├── app.py                   ← Streamlit web application (Phase 10)
│   └── utils.py                 ← App helper functions (Phase 10)
│
├── tests/
│   ├── test_data_loader.py      ← Dataset loader & integrity unit tests (Phase 3)
│   ├── test_preprocessing.py    ← Preprocessing pipeline unit tests (Phase 5)
│   ├── test_model.py            ← DNN & CNN architecture & forward-pass tests (Phase 6)
│   ├── test_training.py         ← Training pipeline & callback unit tests (Phase 7)
│   ├── test_evaluation.py       ← Evaluation metrics & reporting unit tests (Phase 8)
│   ├── test_optimization.py     ← Optimization & test-isolation unit tests (Phase 9)
│   ├── test_app_utils.py        ← Streamlit app utilities unit tests (Phase 10)
│   └── test_phase11_integration.py ← End-to-end integration & validation tests (Phase 11)
│
├── reports/
│   ├── EDA_REPORT.md            ← Comprehensive EDA statistical report (Phase 4)
│   ├── figures/                 ← Saved EDA charts, plots, and sample grids
│   ├── training/                ← Training histories, comparison reports & plots (Phase 7)
│   ├── evaluation/              ← Test classification reports, confusion matrices & plots (Phase 8)
│   └── optimization/            ← Validation-only optimization comparison, histories & plots (Phase 9)
│
└── docs/
    ├── DATASET_INFORMATION.md   ← Detailed Fashion-MNIST provenance & taxonomy
    ├── DEPLOYMENT_PLAN.md       ← Cloud hosting & Streamlit deployment plan
    ├── ENVIRONMENT_SETUP.md     ← Complete student setup & troubleshooting guide
    ├── MODEL_ARCHITECTURES.md   ← DNN & CNN design guide (Phase 6)
    ├── MODEL_TRAINING_GUIDE.md  ← Beginner-friendly training & callbacks guide (Phase 7)
    ├── PREPROCESSING_GUIDE.md   ← Beginner-friendly preprocessing guide
    ├── PROJECT_OVERVIEW.md      ← Full project explanation
    ├── REQUIREMENTS.md          ← Functional & non-functional requirements
    ├── SYSTEM_ARCHITECTURE.md   ← Architecture & data flow diagrams
    ├── PROJECT_ROADMAP.md       ← 12-phase detailed roadmap
    └── PHASE_TRACKER.md         ← Live phase progress & commit logs
```

---

## 🚀 Quick Start & Environment Verification

```bash
# 1. Clone the repository
git clone https://github.com/silentHarsh/SDP.git
cd SDP

# 2. Create and activate virtual environment (.venv)
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
# or: .\.venv\Scripts\activate.bat (Windows CMD)
# or: source .venv/bin/activate (Linux/macOS)

# 3. Install pinned dependencies (Phase 2)
pip install -r requirements.txt

# 4. Verify complete environment & neural network forward pass (Phase 2)
python setup_check.py

# 5. Run dataset inspection & verification (Phase 3)
python scripts/inspect_dataset.py

# 6. Execute full unit test suite (Phases 3, 5 & 6)
python -m unittest discover tests -v

# 7. Launch JupyterLab to explore 01_EDA.ipynb (Phase 4)
jupyter lab notebooks/01_EDA.ipynb

# 8. Run data preprocessing pipeline (Phase 5)
python src/preprocessing.py

# 9. Inspect DNN and CNN model architectures & run forward passes (Phase 6)
python src/model_dnn.py
python src/model_cnn.py

# 10. Train DNN and CNN models (Phase 7 — test set remains untouched)
python scripts/train_models.py --epochs 20 --batch-size 128 --seed 42

# 11. Evaluate both models on the held-out 10,000 test images (Phase 8)
python scripts/evaluate_models.py

# 12. Launch the Streamlit web application locally (Phase 10)
streamlit run app/app.py

# 13. Run Phase 11 integration tests & latency benchmark
python scripts/run_phase11_tests.py
```

### 🌐 Render Deployment Configuration (`render.yaml`)
The production service is configured via [render.yaml](render.yaml), [.python-version](.python-version), and [requirements-render.txt](requirements-render.txt) and deployed on `master` at **[https://sdp-zqku.onrender.com](https://sdp-zqku.onrender.com)**:
- **Runtime:** Python `3.11.11` (`.python-version` & `PYTHON_VERSION=3.11.11`)
- **Build Command:** `pip install -r requirements-render.txt`
- **Start Command:** `streamlit run app/app.py --server.address 0.0.0.0 --server.port $PORT`
- **Model Artifact:** `models/checkpoints/cnn_optimized_best.keras` (`4.89 MB`, tracked for production serving)
- **Environment Variables:** `TF_CPP_MIN_LOG_LEVEL=2`, `TF_ENABLE_ONEDNN_OPTS=0`, `STREAMLIT_SERVER_HEADLESS=true`, `STREAMLIT_BROWSER_GATHER_USAGE_STATS=false`
- **Free-Tier Note:** Render free-tier instances sleep after inactivity, causing a ~30–50s cold-start delay on the first request.

---

## 📊 Technology Stack

| Category | Technology |
|----------|-----------|
| Language | Python 3.10+ |
| Deep Learning | TensorFlow 2.x / Keras |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| ML Utilities | Scikit-learn |
| Frontend | Streamlit |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

---

## 📅 Project Roadmap

**12 out of 12 phases completed — 100% overall progress.**

| Phase | Title | Status | Commit |
|-------|-------|--------|--------|
| Phase 1 | Project Understanding & Planning | ✅ Completed | [`b2db9f9`](https://github.com/silentHarsh/SDP/commit/b2db9f9) |
| Phase 2 | Environment & Technology Setup | ✅ Completed | [`3f73e10`](https://github.com/silentHarsh/SDP/commit/3f73e10) |
| Phase 3 | Dataset Collection | ✅ Completed | [`99ebaec`](https://github.com/silentHarsh/SDP/commit/99ebaec) |
| Phase 4 | Exploratory Data Analysis | ✅ Completed | [`5ffaa60`](https://github.com/silentHarsh/SDP/commit/5ffaa60) |
| Phase 5 | Data Preprocessing | ✅ Completed | [`0ac36d7`](https://github.com/silentHarsh/SDP/commit/0ac36d7) |
| Phase 6 | Model Development | ✅ Completed | [`cc0e09e`](https://github.com/silentHarsh/SDP/commit/cc0e09e) |
| Phase 7 | Model Training | ✅ Completed | [`c79fe4c`](https://github.com/silentHarsh/SDP/commit/c79fe4c) |
| Phase 8 | Model Evaluation | ✅ Completed | [`1577ae9`](https://github.com/silentHarsh/SDP/commit/1577ae9) |
| Phase 9 | Model Optimization | ✅ Completed | [`0e8182a`](https://github.com/silentHarsh/SDP/commit/0e8182a) |
| Phase 10 | Frontend & Backend Development, Streamlit Integration and Render Deployment | ✅ Completed | [`aa88dea`](https://github.com/silentHarsh/SDP/commit/aa88dea9e580cce03f0471de05ac84e9070e735c) |
| Phase 11 | Integration & Testing | ✅ Completed | [`4b26dac`](https://github.com/silentHarsh/SDP/commit/4b26dacb5dc09308c23e80ea770539ffc79e0ebd) |
| Phase 12 | Final Deployment and Documentation | ✅ Completed | [`2e4c7a7`](https://github.com/silentHarsh/SDP/commit/2e4c7a75b3eebc2c777ae3ead629e41091db4c68) |

---

## 📄 Documentation

- [Project Overview](docs/PROJECT_OVERVIEW.md)
- [Requirements](docs/REQUIREMENTS.md)
- [System Architecture](docs/SYSTEM_ARCHITECTURE.md)
- [Project Roadmap](docs/PROJECT_ROADMAP.md)
- [Phase Tracker](docs/PHASE_TRACKER.md)
- [Environment Setup](docs/ENVIRONMENT_SETUP.md)
- [Dataset Information](docs/DATASET_INFORMATION.md)
- [Preprocessing Guide](docs/PREPROCESSING_GUIDE.md)
- [Model Architectures Guide](docs/MODEL_ARCHITECTURES.md)
- [Model Training Guide](docs/MODEL_TRAINING_GUIDE.md)
- [Model Optimization Guide](docs/MODEL_OPTIMIZATION_GUIDE.md)
- [Deployment Plan](docs/DEPLOYMENT_PLAN.md)
- [Phase 11 Integration Audit](docs/PHASE11_INTEGRATION_AUDIT.md)
- [Phase 11 Testing Report](docs/PHASE11_TESTING_REPORT.md)
- [Phase 12 Final Audit](docs/PHASE12_FINAL_AUDIT.md)
- [Final Project Report](docs/FINAL_PROJECT_REPORT.md)
- [Deployment & Reproducibility Guide](docs/DEPLOYMENT_GUIDE.md)
- [Final Testing Summary](docs/FINAL_TESTING_SUMMARY.md)
- [Project Demo & Viva Guide](docs/PROJECT_DEMO_GUIDE.md)
- [Agent Instructions](AGENTS.md)

---

## 📜 License

This project is developed for academic purposes at Dayananda Sagar University. All code and documentation are for educational use only.

---

<div align="center">

**Made with ❤️ by Team SDP | B.E. AIML 2025–26**

</div>
