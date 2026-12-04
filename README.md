# 🧥 AI Approach for Fashion Image Classification Using Neural Networks

<div align="center">

![Fashion MNIST](https://img.shields.io/badge/Dataset-Fashion--MNIST-blue?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10+-green?style=for-the-badge&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange?style=for-the-badge&logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red?style=for-the-badge&logo=streamlit)
<<<<<<< HEAD
![Phase](https://img.shields.io/badge/Phase-10%20Completed%20(75.0%25)-brightgreen?style=for-the-badge)
=======
![Phase](https://img.shields.io/badge/Phase-9%20Completed%20(75.0%25)-brightgreen?style=for-the-badge)
>>>>>>> origin/master

**An academic AI/ML project classifying fashion items into 10 categories using Deep Neural Networks and CNNs.**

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

## 📌 Project Overview

This project uses **Deep Neural Networks (DNN)** and **Convolutional Neural Networks (CNN)** to automatically classify fashion images into 10 distinct clothing and accessory categories. It is built on the **Fashion-MNIST** dataset — a modern benchmark for image classification tasks.

### 🎯 Real-World Applications
- **Smart Retail** – Automated product tagging in physical stores
- **E-Commerce** – Intelligent product search and recommendation engines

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
├── requirements.txt             ← Pinned Python dependencies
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
│   └── 06_model_evaluation.ipynb ← Model Evaluation on Test Set (Phase 8)
│
├── src/
│   ├── data_loader.py           ← Dataset loading & integrity verification (Phase 3)
│   ├── preprocessing.py         ← Data preprocessing pipeline (Phase 5)
│   ├── model_dnn.py             ← DNN architecture (Phase 6)
│   ├── model_cnn.py             ← CNN architecture (Phase 6)
│   ├── training.py              ← Training pipeline & callbacks (Phase 7)
│   └── evaluation.py            ← Test-set evaluation & visualization utilities (Phase 8)
│
├── scripts/
│   ├── inspect_dataset.py             ← Standalone dataset inspection tool
│   ├── generate_eda_figures.py        ← EDA visualization generation pipeline
│   ├── create_eda_notebook.py         ← Programmatic EDA notebook builder
│   ├── create_preprocessing_notebook.py ← Preprocessing notebook builder
│   ├── create_model_notebooks.py      ← DNN & CNN model notebooks builder
│   ├── create_training_notebook.py    ← Model training notebook builder
│   ├── create_evaluation_notebook.py  ← Model evaluation notebook builder
│   ├── train_models.py                ← Full DNN & CNN training CLI (Phase 7)
│   └── evaluate_models.py             ← Full DNN & CNN test evaluation CLI (Phase 8)
│
├── models/
│   └── checkpoints/             ← Local best model checkpoints (ignored by Git)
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
│   └── test_evaluation.py       ← Evaluation metrics & reporting unit tests (Phase 8)
│
├── reports/
│   ├── EDA_REPORT.md            ← Comprehensive EDA statistical report (Phase 4)
│   ├── figures/                 ← Saved EDA charts, plots, and sample grids
│   ├── training/                ← Training histories, comparison reports & plots (Phase 7)
│   └── evaluation/              ← Test classification reports, confusion matrices & plots (Phase 8)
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
```

### 🌐 Render Deployment Steps (Phase 10 / 12)
1. Ensure `requirements.txt`, `app/app.py`, `app/utils.py`, and your chosen model artifact (e.g., `models/checkpoints/cnn_best.keras` or `models/cnn_model.keras`) are available to the service.
2. Create a new **Web Service** on [Render](https://render.com) connected to `https://github.com/silentHarsh/SDP`.
3. Configure the service settings:
   - **Runtime:** Python 3 (`PYTHON_VERSION=3.10.11`)
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app/app.py --server.port $PORT --server.address 0.0.0.0`
4. Set optional environment variables: `TF_CPP_MIN_LOG_LEVEL=2` and `TF_ENABLE_ONEDNN_OPTS=0`.
5. Deploy and open the generated `https://<service>.onrender.com` URL.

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

**9 out of 12 phases completed — 75.0% overall progress.**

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
<<<<<<< HEAD
| Phase 9 | Model Optimization | 🔲 Pending | — |
| Phase 10 | Frontend & Backend Development | ✅ Completed | — |
=======
| Phase 9 | Model Optimization | ✅ Completed | [`0e8182a`](https://github.com/silentHarsh/SDP/commit/0e8182a) |
| Phase 10 | Frontend & Backend Development | 🔲 Pending | — |
>>>>>>> origin/master
| Phase 11 | Integration & Testing | 🔲 Pending | — |
| Phase 12 | Deployment & Documentation | 🔲 Pending | — |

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
- [Agent Instructions](AGENTS.md)

---

## 📜 License

This project is developed for academic purposes at Dayananda Sagar University. All code and documentation are for educational use only.

---

<div align="center">

**Made with ❤️ by Team SDP | B.E. AIML 2025–26**

</div>
