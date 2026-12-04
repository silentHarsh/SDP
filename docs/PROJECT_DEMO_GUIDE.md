# Project Presentation & Live Demo Guide (5–7 Minutes)

> **Project:** AI Approach for Fashion Image Classification Using Neural Networks  
> **Live App:** https://sdp-zqku.onrender.com/  
> **GitHub:** https://github.com/silentHarsh/SDP

---

## 1. Timed 5–7 Minute Demonstration Script

1. **Introduction (0:00–0:40):**
   - Introduce the team (Ayush, Harsh, Kunal, Krishna — B.E. AIML, Dayananda Sagar University) and project title.
2. **Problem Statement (0:40–1:15):**
   - Explain why automated clothing classification matters for e-commerce tagging and visual search, and why subtle garment differences (*Shirt* vs. *T-shirt/top* vs. *Coat*) make it non-trivial.
3. **Dataset — Fashion-MNIST (1:15–1:50):**
   - Explain the `70,000` `28×28` grayscale images across `10` categories (`54,000` train / `6,000` validation / `10,000` held-out test).
4. **Preprocessing Pipeline (1:50–2:25):**
   - Explain grayscale conversion, `28×28` resizing, `[0.0, 1.0]` `float32` normalization, and opt-in background inversion for white-background photos.
5. **Baseline CNN vs. DNN (2:25–3:05):**
   - Explain why a 2D CNN (`91.82%` test accuracy, `225,034` params) outperforms a flattened DNN (`88.38%` test accuracy, `567,434` params) while using `60%` fewer parameters.
6. **Phase 9 Model Optimization (3:05–3:45):**
   - Explain validation-only optimization (never touching the test set): Batch Normalization + Conv/Dense Dropout (`0.2`/`0.4`) + `Adam(0.0005)` improved validation accuracy from `92.10%` to **`92.47%`** and cut the train–val gap from `+3.75%` to `+0.43%`.
7. **Open the Live Deployed App (3:45–4:10):**
   - Open https://sdp-zqku.onrender.com/ (tip: wake it up 1 minute before your presentation so cold-start is already complete!).
   - Point out the sidebar showing `CNN (Phase 9 Optimized)` (`cnn_optimized_best.keras`, `422,314` params).
8. **Upload / Select a Fashion Image (4:10–4:55):**
   - Select a sample (e.g., `9 — Ankle boot` or `7 — Sneaker`) or upload a PNG/JPEG garment image.
   - Show both **Original Image** and **Preprocessed (28×28 Grayscale)** previews.
9. **Explain Prediction & Confidence (4:55–5:25):**
   - Walk through the Top-1 predicted category, confidence percentage, Top-3 predictions, and 10-class probability bar chart, then demonstrate **Clear / Reset Selection**.
10. **Show the Phase 8 Evaluation Dashboard (5:25–6:00):**
    - Switch to `📊 Phase 8 Evaluation Dashboard` to show the `10,000`-image test comparison table, normalized confusion matrices, and per-class F1 scores.
11. **Limitations & Future Scope (6:00–6:30):**
    - Note `28×28` grayscale domain limits and future RGB transfer learning / background removal.
12. **Conclusion (6:30–6:50):**
    - Summarize: 12/12 phases completed, 55/55 automated tests passing, live public deployment ready.

---

## 2. Likely Viva Questions & Concise Answers

1. **Why did you split 60,000 training images into 54,000 train and 6,000 validation?**  
   To tune hyperparameters and trigger early stopping without ever touching the `10,000` held-out test set, preventing data leakage.
2. **Why did the CNN beat the DNN with fewer parameters?**  
   CNNs preserve 2D spatial neighborhoods using shared `3×3` filters (edges, collars, straps), whereas a DNN flattens the image into 784 independent numbers.
3. **What does Batch Normalization do in your optimized CNN?**  
   It normalizes layer activations per mini-batch, stabilizing gradients and reducing the train–validation gap from `+3.75%` to `+0.43%`.
4. **Why is background inversion opt-in instead of automatic?**  
   Fashion-MNIST has bright garments on dark backgrounds. Automatically inverting every image would corrupt images that already match Fashion-MNIST's dark background.
5. **Why did you use validation metrics instead of test accuracy in Phase 9?**  
   Selecting hyperparameters using test accuracy leaks test information into model design and makes test accuracy overly optimistic.
6. **How does the Streamlit app stay fast across predictions?**  
   `load_cached_model` uses `@st.cache_resource` so TensorFlow loads `cnn_optimized_best.keras` once (~785 ms) and reuses it across all user interactions (~19 ms per prediction locally).
