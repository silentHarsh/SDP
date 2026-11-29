# 🧥 AI Approach for Fashion Image Classification Using Neural Networks

<div align="center">

![Fashion MNIST](https://img.shields.io/badge/Dataset-Fashion--MNIST-blue?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10+-green?style=for-the-badge&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=for-the-badge&logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red?style=for-the-badge&logo=streamlit)
![Phase](https://img.shields.io/badge/Phase-1%20Completed-brightgreen?style=for-the-badge)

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
├── README.md                    ← This file
├── AGENTS.md                    ← AI agent instructions & rules
├── requirements.txt             ← Python dependencies (Phase 2)
├── .gitignore                   ← Git ignore rules
│
├── data/
│   ├── raw/                     ← Original Fashion-MNIST files (Phase 3)
│   └── processed/               ← Cleaned & normalized data (Phase 5)
│
├── notebooks/
│   ├── 01_EDA.ipynb             ← Exploratory Data Analysis (Phase 4)
│   ├── 02_preprocessing.ipynb   ← Data Preprocessing (Phase 5)
│   ├── 03_model_dnn.ipynb       ← DNN Model Development (Phase 6)
│   ├── 04_model_cnn.ipynb       ← CNN Model Development (Phase 6)
│   └── 05_evaluation.ipynb      ← Model Evaluation (Phase 8)
│
├── src/
│   ├── data_loader.py           ← Dataset loading utilities (Phase 3)
│   ├── preprocessing.py         ← Data preprocessing pipeline (Phase 5)
│   ├── model_dnn.py             ← DNN architecture (Phase 6)
│   ├── model_cnn.py             ← CNN architecture (Phase 6)
│   ├── train.py                 ← Training pipeline (Phase 7)
│   └── evaluate.py              ← Evaluation pipeline (Phase 8)
│
├── models/
│   ├── dnn_model.h5             ← Saved DNN model (Phase 7)
│   └── cnn_model.h5             ← Saved CNN model (Phase 7)
│
├── app/
│   ├── app.py                   ← Streamlit web application (Phase 10)
│   └── utils.py                 ← App helper functions (Phase 10)
│
├── tests/
│   ├── test_data_loader.py      ← Data loader tests (Phase 11)
│   ├── test_preprocessing.py    ← Preprocessing tests (Phase 11)
│   └── test_model.py            ← Model inference tests (Phase 11)
│
├── reports/
│   └── figures/                 ← Charts, plots, confusion matrices
│
└── docs/
    ├── PROJECT_OVERVIEW.md      ← Full project explanation
    ├── REQUIREMENTS.md          ← All requirements
    ├── SYSTEM_ARCHITECTURE.md   ← Architecture & data flow
    ├── PROJECT_ROADMAP.md       ← 12-phase roadmap
    └── PHASE_TRACKER.md         ← Phase completion status
```

---

## 🚀 Quick Start (After Setup – Phase 2+)

```bash
# 1. Clone the repository
git clone https://github.com/silentHarsh/SDP.git
cd SDP

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Linux/macOS

# 3. Install dependencies (Phase 2)
pip install -r requirements.txt

# 4. Run Streamlit app (Phase 10)
streamlit run app/app.py
```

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

| Phase | Title | Status |
|-------|-------|--------|
| Phase 1 | Project Understanding & Planning | ✅ Completed |
| Phase 2 | Environment & Technology Setup | ✅ Completed |
| Phase 3 | Dataset Collection | ✅ Completed |
| Phase 4 | Exploratory Data Analysis | ✅ Completed |
| Phase 5 | Data Preprocessing | 🔲 Pending |
| Phase 6 | Model Development | 🔲 Pending |
| Phase 7 | Model Training | 🔲 Pending |
| Phase 8 | Model Evaluation | 🔲 Pending |
| Phase 9 | Model Optimization | 🔲 Pending |
| Phase 10 | Frontend & Backend Development | 🔲 Pending |
| Phase 11 | Integration & Testing | 🔲 Pending |
| Phase 12 | Deployment & Documentation | 🔲 Pending |

---

## 📄 Documentation

- [Project Overview](docs/PROJECT_OVERVIEW.md)
- [Requirements](docs/REQUIREMENTS.md)
- [System Architecture](docs/SYSTEM_ARCHITECTURE.md)
- [Project Roadmap](docs/PROJECT_ROADMAP.md)
- [Phase Tracker](docs/PHASE_TRACKER.md)
- [Agent Instructions](AGENTS.md)

---

## 📜 License

This project is developed for academic purposes at Dayananda Sagar University. All code and documentation are for educational use only.

---

<div align="center">

**Made with ❤️ by Team SDP | B.E. AIML 2025–26**

</div>
