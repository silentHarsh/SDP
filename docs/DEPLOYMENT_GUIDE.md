# Deployment & Reproducibility Guide

> **Project:** AI Approach for Fashion Image Classification Using Neural Networks  
> **Live URL:** https://sdp-zqku.onrender.com/  
> **Last Updated:** December 4, 2026

---

## 1. Production Deployment (Render)
The web application is hosted on **Render** using the repository's `master` branch:

| Setting | Value | Source File |
| :--- | :--- | :--- |
| **Service Name** | `fashion-ai-sdp` (`web`, `free` plan) | `render.yaml` |
| **Python Runtime** | `3.11.11` | `.python-version`, `render.yaml` |
| **Build Command** | `pip install -r requirements-render.txt` | `render.yaml` |
| **Start Command** | `streamlit run app/app.py --server.address 0.0.0.0 --server.port $PORT` | `render.yaml` |
| **Model Artifact** | `models/checkpoints/cnn_optimized_best.keras` (`CNN_cand_3_bn_drop04_adam_lr0005`) | Tracked in Git |
| **Environment Vars** | `TF_CPP_MIN_LOG_LEVEL=2`, `TF_ENABLE_ONEDNN_OPTS=0`, `STREAMLIT_SERVER_HEADLESS=true`, `STREAMLIT_BROWSER_GATHER_USAGE_STATS=false` | `render.yaml` |

### Free-Tier Behavior
- Render free-tier web services spin down after inactivity. The first request after sleep shows Render's wake-up screen (`~30–50s`) before transitioning automatically to the live Streamlit UI (`HTTP 200`).
- No API keys, database credentials, or external secrets are required.

---

## 2. Running Locally (Windows PowerShell)

```powershell
# 1. Clone repository
git clone https://github.com/silentHarsh/SDP.git
cd SDP

# 2. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Streamlit application
streamlit run app/app.py
```

On Linux/macOS, activate with `source .venv/bin/activate`.

---

## 3. Verifying the Environment & Integration Suite

```powershell
# Run all 55 unit and integration tests + CPU inference benchmark
python scripts/run_phase11_tests.py
```

---

## 4. Model Artifact Discovery
`app/utils.py` (`discover_available_models`) automatically resolves relative paths under `models/` in priority order:
1. `cnn_optimized` -> `models/checkpoints/cnn_optimized_best.keras` (default in production)
2. `cnn_baseline` -> `models/checkpoints/cnn_best.keras` (available locally if Phase 7 trained)
3. `dnn_baseline` -> `models/checkpoints/dnn_best.keras` (available locally if Phase 7 trained)
