# Application Directory (`app/`) — Streamlit Web Interface Plan

This directory holds the Streamlit web frontend for **AI Approach for Fashion Image Classification Using Neural Networks**.

## Current Status (Phase 5)
- `streamlit_smoketest.py`: Environment verification smoke-test application created and verified in Phase 2 (`HTTP 200` on port `8501`).
- Final application (`app.py` and `utils.py`) will be implemented in **Phase 10** after models are trained (Phase 7), evaluated (Phase 8), and optimized (Phase 9).

## Planned Application Structure (Phase 10)
```text
app/
├── README.md                 # This architectural plan
├── streamlit_smoketest.py    # Phase 2 environment verification smoke test
├── app.py                    # Main Streamlit entry point (streamlit run app/app.py)
└── utils.py                  # Relative-path model caching (@st.cache_resource), image preprocessing, & inference helpers
```

## Planned User Features
1. **Project Title & Introduction:** Clear overview of Fashion-MNIST classification and smart retail/e-commerce use cases.
2. **Image Upload & Preview:** File uploader (`PNG`, `JPG`, `JPEG`, `WEBP`) displaying the uploaded garment image alongside the preprocessed 28x28 grayscale preview.
3. **Real-Time Preprocessing:** Converts uploaded images to grayscale, resizes to `28x28`, normalizes pixels to `[0.0, 1.0]` (`float32`), and formats tensors cleanly.
4. **Prediction Results:** Displays predicted category (0–9), confidence percentage, and **Top-3 predictions** ranked by probability.
5. **Error Handling:** Clear, friendly error messages when an unsupported or corrupted file is uploaded.
6. **About & Team Section:** Architecture notes, academic details (Dayananda Sagar University), and team roster.
