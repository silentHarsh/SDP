# Environment Setup Guide — AI Fashion Image Classifier

> **Document Version:** 1.0  
> **Phase:** Phase 2 — Environment and Technology Setup  
> **Last Updated:** November 2026  

---

## 1. System Requirements & Prerequisites

- **Operating System:** Windows 10/11 (64-bit), Ubuntu 20.04+, or macOS 12+
- **Python Version:** Python 3.10.x (Recommended: 3.10.11)
- **Git:** Git 2.40+ installed and configured
- **Hardware Requirement:** Standard student laptop (CPU: 4 cores, RAM: 8GB+, Disk: 10GB free)

---

## 2. Pinned Technology Stack & Dependencies

The complete dependency manifest is defined in [`requirements.txt`](../requirements.txt):

| Category | Package | Version | Purpose & Architecture Rationale |
| :--- | :--- | :--- | :--- |
| **Deep Learning** | `tensorflow` | `2.21.0` | Industry-standard DL engine; runs natively in CPU mode on Windows. |
| **High-level API** | `keras` | `3.12.2` | High-level neural network abstraction bundled with modern TensorFlow. |
| **Numerical Computing** | `numpy` | `2.2.6` | High-performance array operations for pixel tensor manipulations. |
| **Data Processing** | `pandas` | `2.3.3` | Tabular data analysis, summaries, and exploratory metrics. |
| **Visualisation** | `matplotlib` | `3.10.9` | Fundamental 2D plotting (training curves, image arrays, metrics). |
| **Visualisation** | `seaborn` | `0.13.2` | High-level statistical charts and confusion matrix heatmaps. |
| **Machine Learning** | `scikit-learn` | `1.7.2` | Evaluation metrics (precision, recall, F1, confusion matrix) & utilities. |
| **Web Application** | `streamlit` | `1.65.0` | Python-native interactive web application for model inference UI. |
| **Image Processing** | `pillow` | `12.2.0` | Image reading, resizing, converting to grayscale, and array casting. |
| **Notebooks** | `jupyterlab` | `4.6.6` | Interactive prototyping and exploratory data analysis environment. |
| **Kernel Provider** | `ipykernel` | `7.3.0` | Connects virtual environment directly into JupyterLab as a dedicated kernel. |

---

## 3. Step-by-Step Setup Instructions (Windows)

### Step 3.1 — Open Terminal in Project Root
Open PowerShell or CMD and navigate to the project directory:
```powershell
cd "c:\Users\Harsh Kumawat\OneDrive\Documents\SDP"
```

### Step 3.2 — Create the Virtual Environment
Create a dedicated `.venv` virtual environment:
```powershell
python -m venv .venv
```

### Step 3.3 — Activate the Virtual Environment
- **Windows PowerShell:**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
  *(If execution policy restricts running scripts, execute `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`)*
- **Windows Command Prompt (CMD):**
  ```cmd
  .venv\Scripts\activate.bat
  ```

### Step 3.4 — Upgrade pip & Install Dependencies
```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## 4. Environment Verification (`setup_check.py`)

A comprehensive verification script [`setup_check.py`](../setup_check.py) is located in the repository root.

Run verification:
```powershell
.\.venv\Scripts\python setup_check.py
```

### What `setup_check.py` Verifies:
1. Python version >= 3.10.
2. Imports and builds of NumPy, Pandas, Matplotlib, Seaborn, and Scikit-learn.
3. TensorFlow 2.x and Keras 3.x imports and physical CPU device registration.
4. **Neural Network Forward Pass:**
   - Constructs a sequential neural model: `Input(784) -> Dense(16, ReLU) -> Dense(10, Softmax)`.
   - Passes a dummy tensor of shape `(1, 784)`.
   - Validates that the output shape is `(1, 10)` and that class probabilities sum to `1.0`.
5. Streamlit, Pillow, JupyterLab, and ipykernel imports.

---

## 5. Running the Streamlit Smoke Test

A dedicated Phase 2 smoke test is provided at [`app/streamlit_smoketest.py`](../app/streamlit_smoketest.py):

```powershell
.\.venv\Scripts\python -m streamlit run app/streamlit_smoketest.py
```
Open your browser at `http://localhost:8501`. It displays all environment versions and confirms that the local inference loop runs without issues.

---

## 6. JupyterLab & Custom Kernel Registration

To enable the project-specific kernel in JupyterLab:

```powershell
.\.venv\Scripts\python -m ipykernel install --user --name "SDP-Fashion-AI" --display-name "SDP-Fashion-AI"
```

Verify available kernels:
```powershell
jupyter kernelspec list
```
Launch JupyterLab:
```powershell
.\.venv\Scripts\python -m jupyterlab
```
In JupyterLab, select kernel **`SDP-Fashion-AI`** for any notebook.

---

## 7. Common Issues and Troubleshooting

| Problem | Cause | Resolution |
| :--- | :--- | :--- |
| **PowerShell Execution Policy Error** (`PSSecurityException`) | Windows blocks `.ps1` execution by default. | Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` in PowerShell. |
| **TensorFlow GPU Warning** | TensorFlow >= 2.11 does not support native Windows GPU. | Normal on Windows; CPU mode is used and performs reliably for Fashion-MNIST. |
| **NumPy Compatibility Warnings** | Older TF versions had conflicts with NumPy 2.x. | TensorFlow 2.21+ supports NumPy 2.2+ natively. |
| **Port 8501 Already in Use** | An existing Streamlit instance is running. | Run `streamlit run app/streamlit_smoketest.py --server.port 8502`. |
