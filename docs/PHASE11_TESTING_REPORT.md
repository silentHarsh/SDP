# Phase 11 — Integration & System Testing Report

> **Project:** AI Approach for Fashion Image Classification Using Neural Networks  
> **Repository:** https://github.com/silentHarsh/SDP  
> **Live Application:** https://sdp-zqku.onrender.com/  
> **Phase:** Phase 11 — Integration & Testing  
> **Date:** December 4, 2026

---

## 1. Testing Environment
- **Local OS / Hardware:** Windows (14 logical CPU cores, CPU-only TensorFlow)
- **Local Python / Stack:** Python 3.10+ (`.venv`), TensorFlow `2.21.0`, Keras `3.12.2`, Streamlit, Pillow, NumPy, Pandas
- **Live Render Runtime:** Python `3.11.11` (`.python-version` & `render.yaml`), `requirements-render.txt`, free-tier web service (`streamlit run app/app.py --server.address 0.0.0.0 --server.port $PORT`)

---

## 2. Integration Architecture
- **Frontend (`app/app.py`):** Streamlit UI with sidebar model selector, opt-in background inversion toggle, `Clear / Reset Selection` button, and 3 tabs (`Classify Image`, `Phase 8 Evaluation Dashboard`, `About & Architecture`).
- **Backend / Inference (`app/utils.py`):** In-process relative-path model discovery (`discover_available_models`), `@st.cache_resource` model caching (`load_cached_model`), safe in-memory PIL decoding (`decode_image`), 28×28 grayscale `[0.0, 1.0]` `float32` preprocessing (`preprocess_image`), and Top-K prediction (`predict_fashion_item`).
- **Model Artifact:** `models/checkpoints/cnn_optimized_best.keras` (`CNN_cand_3_bn_drop04_adam_lr0005`, `422,314` parameters).

---

## 3. Tests Performed
1. **Automated Unit & Integration Suite (`scripts/run_phase11_tests.py` / `unittest discover tests`):**
   - Phase 3–9 regression tests (`test_data_loader.py`, `test_preprocessing.py`, `test_model.py`, `test_training.py`, `test_evaluation.py`, `test_optimization.py`)
   - Phase 10 app utility tests (`tests/test_app_utils.py`)
   - Phase 11 integration tests (`tests/test_phase11_integration.py`): genuine `cnn_optimized_best.keras` loading, 10-category validation-sample inference, PNG/JPEG/RGBA/grayscale/1x200/2048x2048 preprocessing, corrupted/empty/PDF/non-image rejection, path-leakage checks, mocked NaN prediction failure, and `@st.cache_resource` caching.
2. **Local Streamlit Startup Verification:** Headless launch of `app/app.py` on `localhost:8509`.
3. **Live Render Deployment Verification (`https://sdp-zqku.onrender.com/`):** Browser verification of homepage load, cold-start wake-up, sidebar specs, `Classify Image` tab (`9 — Ankle boot` sample prediction), `Phase 8 Evaluation Dashboard` tab, and `About & Architecture` tab.

---

## 4. Tests Passed
- **Automated Suite:** **`55 / 55` tests passed** in `22.789s` (`OK`, `0` skipped, `0` failed).
- **Live Render Deployment:** All 3 tabs loaded with HTTP `200`, `0` Streamlit exception tracebacks, `0` broken images, and valid `cnn_optimized_best.keras` inference (`Ankle boot (Class 9)` at `99.96%` confidence).

---

## 5. Tests Failed
- **None (`0` failures).**

---

## 6. Bugs Discovered
1. **Path Exposure in Error Messages:** `load_keras_model` and `decode_image` included full local/server file paths in exception text displayed by `st.error(...)`.
2. **Decompression Bomb Handling:** `decode_image` did not explicitly catch `Image.DecompressionBombError` for extreme-dimension images.
3. **Missing One-Click Reset Control:** `app/app.py` lacked an explicit `Clear / Reset Selection` button to clear both uploaded files and sample gallery choices together.
4. **Minor Doc Mismatch:** `requirements-render.txt` header comment stated Python `3.10.11` instead of `3.11.11`.

---

## 7. Bugs Fixed
- Updated `app/utils.py` (`load_keras_model`, `decode_image`) to use filename-only references (`resolved.name`, `path.name`) and catch `Image.DecompressionBombError`.
- Updated `app/app.py` to sanitize unexpected model-load/prediction error banners and added a `🔄 Clear / Reset Selection` button backed by `st.session_state`.
- Updated `requirements-render.txt` header comment to Python `3.11.11`.

---

## 8. Model Integration Verification (Genuine Checkpoint)
- **Discovered First:** `cnn_optimized` -> `models/checkpoints/cnn_optimized_best.keras` (`CNN_cand_3_bn_drop04_adam_lr0005`).
- **Input / Output Shapes:** `(None, 28, 28, 1)` -> `(None, 10)`, `422,314` parameters.
- **Class Mapping:** Matches Fashion-MNIST `0–9` (`T-shirt/top` through `Ankle boot`).
- **Multi-Category Validation Check:** Passed genuine inference across all 10 Fashion-MNIST validation categories (`>= 7/10` ground-truth match, descending Top-3 confidences, probability sum `≈ 1.0`).

---

## 9. Frontend / Backend Integration Verification
- Verified locally via `tests/test_app_utils.py`, `tests/test_phase11_integration.py`, and headless Streamlit startup.
- Verified end-to-end UI flow (model specs, sample selection, original & 28×28 grayscale previews, Top-1 metric, Top-3 progress bars, and 10-class probability bar chart) on the live Render deployment.

---

## 10. Deployment Verification (Live Render)
- **URL:** `https://sdp-zqku.onrender.com/`
- **Cold Start:** Free-tier instance briefly returned Render's HTTP `503` wake-up page before transitioning cleanly to HTTP `200` (`Fashion AI — Image Classifier`).
- **Observed Prediction (`9 — Ankle boot`):** `Ankle boot (Class 9)` — `99.96%` confidence (`323.11 ms` inference time); Top-3: `#1 Ankle boot (99.96%)`, `#2 Sneaker (0.04%)`, `#3 Sandal (0.00%)`.
- **Phase 8 Dashboard & About Tabs:** All tables, metrics (`91.82%` CNN / `88.38%` DNN), and 4 evaluation figures rendered cleanly.
- **Note:** The Render deployment was running commit `3bfb255`; our Phase 11 error-sanitization and Reset button improvements in `app/app.py` and `app/utils.py` will take effect on Render after pushing Phase 11 and Render's auto-redeploy.

---

## 11. Performance Measurements (Local CPU)
Measured via `scripts/run_phase11_tests.py` on `cnn_optimized_best.keras`:
- **Model Load Time:** `785.06 ms` (cached across interactions via `@st.cache_resource`)
- **Image Preprocessing Time (`256×256` RGB -> `28×28×1`):** `1.47 ms`
- **Mean Prediction Latency (5 runs):** `18.77 ms` (live Render single-image inference observed at `323.11 ms`)

---

## 12. Remaining Limitations
- **Render Free-Tier Cold Starts:** Initial requests after inactivity experience ~30–60s wake-up delay.
- **Minor UI Truncation:** At 1280×800 viewport width, `st.metric` slightly truncates `"Ankle boot (Class 9)"` visually with an ellipsis (`"Ankle boot (Clas..."`), though full text is in the DOM and Top-3 list.
- **Real-World Photos:** Fashion-MNIST is trained on 28×28 centered bright garments on dark backgrounds; real-world photos with bright backgrounds require toggling `Invert image brightness`.
