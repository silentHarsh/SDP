# Website Deployment Architecture & Cloud Hosting Plan

> **Document Version:** 1.1  
> **Phase:** Phase 5 — Deployment Preparation (Updated in Phase 10)  
> **Authors:** SDP Engineering Team (Ayush, Harsh, Kunal, Krishna)  
> **Live Production URL:** [https://sdp-zqku.onrender.com](https://sdp-zqku.onrender.com)  
> **Target Final Release:** Phase 12  
> **Last Updated:** December 4, 2026  

---

> **Phase 10 Production Update:** As of December 4, 2026, the Streamlit application is live on **Render** at [https://sdp-zqku.onrender.com](https://sdp-zqku.onrender.com) (commit `aa88dea`), configured via `render.yaml`, `.python-version` (`3.11.11`), and `requirements-render.txt`, serving the Phase 9 optimized CNN (`models/checkpoints/cnn_optimized_best.keras`, `4.89 MB`). Note that Render free-tier instances experience a ~30–50s cold-start delay after inactivity.

---

## 1. Executive Summary & Vision

The primary objective is to deploy our **AI Fashion Image Classifier** as a public web application accessible via a persistent URL. The deployed service will allow users (professors, students, evaluators, and the general public) to:
1. Upload any clothing photo or apparel snapshot.
2. Automatically preprocess and feed the image into our trained neural network.
3. View the predicted fashion category (one of 10 Fashion-MNIST classes).
4. Inspect probability confidence percentages and top-3 ranking candidates.

---

## 2. Cloud Hosting Platform Evaluation

To select the most reliable, zero-cost, beginner-friendly hosting environment, we evaluated the primary platforms:

| Platform | Runtime / Support | Free Tier Suitability | Setup Complexity | Assessment & Recommendation |
| :--- | :--- | :--- | :--- | :--- |
| **Streamlit Community Cloud** | Native Python + Streamlit; automated GitHub CI/CD integration | **100% Free** (1 GB RAM, continuous deployment) | **Minimal (1-click)** | **🏆 RECOMMENDED:** Directly deploys from GitHub repo; automatic redeployment on git push; native Streamlit optimization. |
| **Hugging Face Spaces** | Python + Streamlit or Gradio; Docker support | **Free** (2 vCPU, 16 GB RAM) | Moderate | **Strong Alternative:** Excellent compute quota, but requires setting up Space repository or Git remote sync. |
| **GitHub Pages** | Static HTML/CSS/JS only | Free | Low | **❌ INCOMPATIBLE:** Does not provide a Python backend or TensorFlow runtime; cannot run model inference. |
| **Render / Railway** | Full container / Web service | Limited free hours / Credit cards required | Moderate | Not recommended for academic projects due to sleep timers and free-tier billing cliffs. |

### 🏆 Selected Platform: **Streamlit Community Cloud**
- **Direct GitHub Synchronization:** Connects directly to `https://github.com/silentHarsh/SDP` on branch `master`.
- **Resource Compatibility:** The trained CNN model (`models/cnn_model.h5`) will occupy approximately 3–5 MB; TensorFlow CPU inference consumes ~300–450 MB RAM, fitting within Streamlit Cloud's 1 GB free allocation.
- **Persistent Public URL:** Yields a shareable web URL such as `https://fashion-ai-sdp.streamlit.app`.
- **Required Python Version:** Python **3.10** (matching local `.venv` Python `3.10.11`, configured in Streamlit Cloud's Advanced Settings upon deployment).
- **Dependency Management:** Managed via the root `requirements.txt` with pinned CPU-compatible versions (`tensorflow==2.21.0`, `streamlit==1.65.0`, `pillow==12.2.0`, `numpy==2.2.6`). Note: `requirements.txt` uses `tensorflow` (CPU-native on Linux/Windows containers) rather than GPU CUDA builds to ensure fast, reliable cloud container builds.

---

## 3. Step-by-Step Deployment Workflow & Continuous Updates

### 3.1 Initial Deployment Steps (To Be Executed in Phase 12)
1. Ensure trained model weights (`models/cnn_model.h5`), `app/app.py`, and `requirements.txt` are committed and pushed to `origin master`.
2. Sign in to [share.streamlit.io](https://share.streamlit.io) using the GitHub account (`silentHarsh`).
3. Click **New app** and select:
   - **Repository:** `silentHarsh/SDP`
   - **Branch:** `master`
   - **Main file path:** `app/app.py`
4. Open **Advanced settings** and set **Python version** to `3.10`.
5. Click **Deploy** and monitor the build logs until the application is live.

### 3.2 Automatic Live Updates via GitHub
- Streamlit Community Cloud watches the `master` branch of `silentHarsh/SDP`.
- Whenever a new commit is pushed to `master` (e.g. `git push origin master`), Streamlit Cloud automatically detects the change, pulls the updated code, reinstalls `requirements.txt` if modified, and restarts `app/app.py` with the latest changes.

### 3.3 Environment Variables
- **No API keys, passwords, or secret tokens are required.**
- Optional non-secret runtime environment variables (set in Streamlit Cloud Secrets/Env or `os.environ` in `app/app.py` before importing TensorFlow):
  - `TF_CPP_MIN_LOG_LEVEL=2` (reduces TensorFlow startup INFO/WARNING logs)
  - `TF_ENABLE_ONEDNN_OPTS=0` (ensures deterministic numerical behavior)

### 3.4 Free-Tier Limitations
- **Memory Cap:** ~1 GB RAM per app container (keep model size compact and avoid loading training datasets at runtime).
- **App Hibernation:** Apps without traffic for several days enter sleep mode and automatically wake up in ~10–30 seconds when a visitor opens the URL.
- **CPU-Only Execution:** Inference runs on shared CPU cores (single-image Fashion-MNIST CNN inference takes < 100 ms, so CPU speed is more than sufficient).
- **Ephemeral Filesystem:** Local disk writes are reset on container restarts; the app only reads pre-trained model weights and processes uploaded images in memory.

---

## 3. End-to-End Deployment Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    GitHub Repository                        │
│             https://github.com/silentHarsh/SDP              │
│                       (Branch: master)                      │
└──────────────────────────────┬──────────────────────────────┘
                               │ Webhook Trigger on 'git push'
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                 Streamlit Community Cloud                   │
│                                                             │
│  1. Container Build:                                        │
│     • Provisions Python 3.10 runtime                        │
│     • Executes: pip install -r requirements.txt             │
│                                                             │
│  2. Startup Command:                                        │
│     • streamlit run app/app.py                              │
│                                                             │
│  3. Inference Pipeline:                                     │
│     • Caches loaded model via @st.cache_resource            │
│     • User uploads image (PNG/JPEG)                         │
│     • utils.py converts to grayscale & resizes (28x28)      │
│     • Scales pixels to [0.0, 1.0] float32                   │
│     • Model executes forward pass                           │
│     • UI renders prediction & top-3 confidence bar chart    │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                   Public Web Browser                        │
│           https://fashion-ai-sdp.streamlit.app              │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. Planned Frontend User Interface (`app/app.py`)

In Phase 10, the complete user interface will be developed with the following features:

1. **Header & Context:**
   - Title: `🧥 AI Approach for Fashion Image Classification`
   - Overview of the 10 fashion categories and academic project context.
2. **Interactive Input Options:**
   - **File Uploader:** Drag-and-drop support for JPG, PNG, and WebP images.
   - **Sample Image Gallery:** Pre-loaded test samples for one-click testing without uploading files.
3. **Real-Time Preprocessing Preview:**
   - Displays original upload alongside its preprocessed $28 \times 28$ grayscale representation.
4. **Prediction Dashboard:**
   - Top-1 Predicted Class Name with confidence percentage (e.g. `Sneaker — 96.4% confidence`).
   - Top-3 candidate predictions ranked by probability.
   - Interactive horizontal probability bar chart across all 10 categories.
   - Clear, beginner-friendly error messages for invalid, corrupt, or unsupported uploads.
5. **About & Sidebar:**
   - Model architecture selector (compare DNN baseline vs. CNN).
   - About project section explaining how the neural network classifies the 10 Fashion-MNIST categories.
   - Team information (Ayush, Harsh, Kunal, Krishna) and academic attribution (Dayananda Sagar University).
   - Link to GitHub repository (`https://github.com/silentHarsh/SDP`).

---

## 5. Storage Strategy for Models and Datasets

1. **Model Weights (`models/*.h5`):**
   - The final trained CNN model will be compact ($\sim 3 - 5\text{ MB}$).
   - Small enough to be hosted in GitHub releases or tracked via Git LFS / cloud download helper inside `app/utils.py`.
2. **Dataset Storage:**
   - Raw dataset files will **never** be deployed with the web application. The web app only needs model weights and runtime inference libraries.
3. **No Hardcoded Absolute Paths:**
   - All file operations must use relative path resolution:
     ```python
     MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "cnn_model.h5")
     ```

---

## 6. Deployment-Readiness Checklist

- [x] Reproducible dependency manifest (`requirements.txt`).
- [x] Preprocessing normalization pipeline verified (`src/preprocessing.py`).
- [x] Smoke-test Streamlit app tested (`app/streamlit_smoketest.py`).
- [x] Zero hardcoded absolute paths in application modules.
- [x] Zero credentials or API keys required in codebase.
- [x] Trained CNN model artifacts generated in Phases 7 & 9 (`models/checkpoints/cnn_optimized_best.keras` tracked for production serving).
- [x] Full user-facing application implemented (`app/app.py`, `app/utils.py`) — *Completed in Phase 10*.
- [x] Render production deployment live at [https://sdp-zqku.onrender.com](https://sdp-zqku.onrender.com) (`render.yaml`, `.python-version`, `requirements-render.txt`) — *Completed in Phase 10*.
- [ ] Integration and end-to-end testing verified — *Scheduled for Phase 11*.
- [ ] Final deployment review and release documentation (`v1.0.0`) — *Scheduled for Phase 12*.

---

## 7. Common Deployment Pitfalls & Mitigations

| Issue | Root Cause | Built-in Mitigation |
| :--- | :--- | :--- |
| **Model reloading on every click** | Streamlit reruns scripts on user interaction. | Wrap model loading in `@st.cache_resource` so weights load into RAM only once at startup. |
| **Color channel mismatch** | Uploaded user photos are RGB (3 channels); model expects 1 channel. | Preprocessing automatically applies Pillow `.convert('L')` to force grayscale format. |
| **Build timeout on large wheels** | Installing heavy GPU libraries on CPU containers. | Our `requirements.txt` targets CPU builds, keeping image sizes small and build times under 90 seconds. |
