# Phase 11 — Integration & System Audit

> **Project:** AI Approach for Fashion Image Classification Using Neural Networks  
> **Repository:** https://github.com/silentHarsh/SDP  
> **Branch:** `master` (synchronized with `origin/master` at `3bfb255` before Phase 11 edits)  
> **Live Application:** https://sdp-zqku.onrender.com/  
> **Audit Date:** December 4, 2026

---

## 1. Git & Branch State Audit
- Local `master` was fast-forwarded from `3740337` (Phase 9 traceability) to `3bfb255` (`docs: update public demo and mark phase 10 completed`).
- Recent Phase 10 commits verified on `origin/master`:
  - `1df9e79` — `Merge pull request #1 from silentHarsh/feature/phase-10-streamlit-app`
  - `c94aaa3` — `fix: configure Render Python 3.11, runtime deps, and model artifact`
  - `aa88dea` — `fix: resolve Streamlit helper import collision`
  - `3bfb255` — `docs: update public demo and mark phase 10 completed`
- No uncommitted changes to tracked files existed at audit start (only untracked local `models/checkpoints/optimization/`).

---

## 2. Phase 10 Architecture & Implementation Findings

| Component | File(s) | Implementation Summary |
| :--- | :--- | :--- |
| **Frontend Framework** | `app/app.py` | Streamlit web application (`st.set_page_config`, sidebar + 3 tabs: Classify Image, Phase 8 Evaluation Dashboard, About & Architecture). No separate REST API; inference runs in-process. |
| **Backend / Inference** | `app/utils.py` | Relative-path model discovery (`discover_available_models`), `@st.cache_resource` caching (`load_cached_model`), PIL decoding/validation (`decode_image`), 28x28 grayscale normalization (`preprocess_image`), and Top-K inference (`predict_fashion_item`). |
| **Model Discovery Priority** | `app/utils.py` (`MODEL_CATALOG`) | Discovers `cnn_optimized` first (`models/checkpoints/cnn_optimized_best.keras`), followed by `cnn_baseline` (`cnn_best.keras`) and `dnn_baseline` (`dnn_best.keras`). |
| **Deployed Artifact** | `models/checkpoints/cnn_optimized_best.keras` | Tracked in Git (`5,129,971` bytes), `CNN_cand_3_bn_drop04_adam_lr0005`, input `(None, 28, 28, 1)`, output `(None, 10)`, `422,314` parameters. |
| **Class Mapping** | `src/data_loader.py` (`LABEL_NAMES`) | Matches Fashion-MNIST 0–9 (`T-shirt/top`, `Trouser`, `Pullover`, `Dress`, `Coat`, `Sandal`, `Shirt`, `Sneaker`, `Bag`, `Ankle boot`). |
| **Deployment Config** | `render.yaml`, `requirements-render.txt`, `.python-version` | Render Python `3.11.11`, build `pip install -r requirements-render.txt`, start `streamlit run app/app.py --server.address 0.0.0.0 --server.port $PORT`, headless mode enabled. |
| **Existing Phase 10 Tests** | `tests/test_app_utils.py` | 6 unit tests covering preprocessing, opt-in inversion, invalid uploads, discovery, missing model, and synthetic CNN/DNN prediction. |

---

## 3. Integration Issues & Improvements Identified
1. **Local File Path Exposure in Error Messages:**
   - `app/utils.py` (`load_keras_model`, `decode_image`) includes full filesystem paths (`{resolved}`, `{path}`) in exception strings, and `app/app.py` displays raw exception text via `st.error(...)`. User-facing errors should not expose server/local paths.
2. **Decompression Bomb / Extreme Dimension Guard:**
   - `decode_image` enforces `MAX_IMAGE_BYTES = 15 MB`, but should also explicitly catch `Image.DecompressionBombError` and guard extreme image dimensions safely.
3. **Explicit Reset / Clear Control:**
   - `app/app.py` currently relies on `st.file_uploader`'s `×` icon and the sample dropdown's `"None (use uploaded image)"`. Adding an explicit **Reset / Clear** button improves the user workflow.
4. **Minor Comment Mismatch in `requirements-render.txt`:**
   - Header comment references Python `3.10.11`, whereas `.python-version` and `render.yaml` pin `3.11.11`.
5. **Phase 11 Test Coverage Gaps:**
   - Need genuine integration tests against the actual `models/checkpoints/cnn_optimized_best.keras` artifact, large/unexpected-dimension/unsupported-format image tests, and performance/latency measurements.
