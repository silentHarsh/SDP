"""
app/app.py — AI Fashion Image Classifier (Streamlit Web Application)
====================================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 10 — Frontend & Backend Development

Run locally:
    streamlit run app/app.py
"""

import io
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Suppress TensorFlow C++ startup logs before TF is imported via utils
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

# Ensure app/ and project root are importable regardless of launch working directory
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import (
    LABEL_NAMES,
    ORDERED_CLASS_NAMES,
    discover_available_models,
    load_cached_model,
    predict_fashion_item,
)

# ─── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fashion AI — Image Classifier",
    page_icon="🧥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─── Sample Gallery Loader (Cached) ───────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_sample_gallery() -> List[Dict[str, Any]]:
    """
    Loads one representative Fashion-MNIST test image per class (0..9) for
    one-click interactive testing. Uses the local processed archive if present,
    otherwise falls back to tf.keras.datasets.fashion_mnist.
    """
    samples: List[Dict[str, Any]] = []
    processed_npz = PROJECT_ROOT / "data" / "processed" / "fashion_mnist_processed.npz"

    try:
        if processed_npz.is_file():
            with np.load(processed_npz) as archive:
                x_test = archive["x_test_cnn"][:, :, :, 0]
                y_test = archive["y_test"]
                x_uint8 = np.clip(x_test * 255.0, 0, 255).astype(np.uint8)
        else:
            import tensorflow as tf

            (_, _), (x_uint8, y_test) = tf.keras.datasets.fashion_mnist.load_data()

        for class_id in range(10):
            matches = np.where(y_test == class_id)[0]
            if len(matches) > 0:
                idx = int(matches[0])
                pil_img = Image.fromarray(x_uint8[idx], mode="L")
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                samples.append(
                    {
                        "class_id": class_id,
                        "class_name": LABEL_NAMES[class_id],
                        "png_bytes": buf.getvalue(),
                    }
                )
    except Exception:
        return []

    return samples


def _render_probability_chart(probabilities: Dict[str, float]) -> None:
    """Renders a clean horizontal bar chart for all 10 class probabilities."""
    classes = list(probabilities.keys())
    scores = [probabilities[c] * 100.0 for c in classes]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    y_pos = np.arange(len(classes))
    colors = ["#2563eb" if s == max(scores) else "#94a3b8" for s in scores]

    bars = ax.barh(y_pos, scores, color=colors, height=0.65)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(classes, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Confidence (%)", fontsize=10)
    ax.set_title("Class Probability Distribution (All 10 Categories)", fontsize=11, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, score in zip(bars, scores):
        ax.text(
            min(score + 1.5, 102),
            bar.get_y() + bar.get_height() / 2.0,
            f"{score:.2f}%",
            va="center",
            ha="left",
            fontsize=9,
        )

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _render_sidebar(
    available_models: Dict[str, Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Renders the sidebar controls and returns (selected_model_info, invert_bg)."""
    with st.sidebar:
        st.header("⚙️ Model & Preprocessing")

        if not available_models:
            st.error(
                "No trained `.keras` or `.h5` models were found in `models/`.\n\n"
                "Run `python scripts/train_models.py` locally to generate the baseline models."
            )
            selected_info = None
        else:
            keys = list(available_models.keys())
            selected_key = st.selectbox(
                "Select Neural Network Model",
                options=keys,
                format_func=lambda k: available_models[k]["label"],
                help="Automatically detects Phase 9 optimized models when available, alongside Phase 7/8 CNN and DNN baselines.",
            )
            selected_info = available_models[selected_key]
            st.caption(f"Loaded artifact: `{selected_info['filename']}`")

        st.markdown("---")
        invert_bg = st.checkbox(
            "Invert image brightness (background inversion)",
            value=False,
            help=(
                "Fashion-MNIST images have bright garments on a dark background. "
                "Enable this ONLY if you upload a dark garment on a bright white background."
            ),
        )

        st.markdown("---")
        st.subheader("👥 Project & Team")
        st.markdown(
            "**AI Approach for Fashion Image Classification Using Neural Networks**\n\n"
            "- **Ayush Anjan Choudhary** (`1DS25AI018`)\n"
            "- **Harsh Kumawat** (`1DS25AI038`)\n"
            "- **Kunal Kumar Singh** (`1DS25AI051`)\n"
            "- **Krishna Arora** (`1DS25AI050`)\n\n"
            "**Institution:** Dayananda Sagar University  \n"
            "**Programme:** B.E. – AI & ML (2025–2026)\n\n"
            "[GitHub Repository](https://github.com/silentHarsh/SDP)"
        )

    return selected_info, invert_bg


def _render_classifier_tab(
    selected_info: Optional[Dict[str, Any]],
    invert_bg: bool,
) -> None:
    """Renders the main interactive image classification workflow."""
    if selected_info is None:
        st.warning("Please train or place a valid model in `models/` before running predictions.")
        return

    try:
        model = load_cached_model(selected_info["path"])
    except Exception:
        st.error(
            f"Could not load model `{selected_info['filename']}`. "
            "Please verify the checkpoint file and try again."
        )
        return

    with st.sidebar:
        st.markdown("---")
        st.subheader("🧠 Active Model Specs")
        st.write(f"**Name:** `{model.name}`")
        st.write(f"**Type:** `{selected_info['model_type'].upper()}`")
        st.write(f"**Input Shape:** `{tuple(model.input_shape[1:])}`")
        st.write(f"**Parameters:** `{model.count_params():,}`")

    if "uploader_nonce" not in st.session_state:
        st.session_state["uploader_nonce"] = 0
    if "sample_choice" not in st.session_state:
        st.session_state["sample_choice"] = "None (use uploaded image)"

    def _reset_selection() -> None:
        """Resets uploaded image and sample dropdown before widgets re-instantiate."""
        st.session_state["uploader_nonce"] += 1
        st.session_state["sample_choice"] = "None (use uploaded image)"

    col_upload, col_gallery = st.columns([1.2, 1.0], gap="large")

    image_bytes: Optional[bytes] = None
    image_source_label: str = ""

    with col_upload:
        st.subheader("📤 Upload Fashion Image")
        uploaded_file = st.file_uploader(
            "Choose a garment image (PNG, JPG, JPEG, WebP)",
            type=["png", "jpg", "jpeg", "webp"],
            key=f"fashion_uploader_{st.session_state['uploader_nonce']}",
            help="RGB, RGBA, and grayscale images are automatically converted to 28x28 grayscale.",
        )
        if uploaded_file is not None:
            image_bytes = uploaded_file.getvalue()
            image_source_label = f"Uploaded file: {uploaded_file.name}"

    with col_gallery:
        st.subheader("🖼️ Or Pick a Sample Test Image")
        samples = load_sample_gallery()
        if samples:
            sample_options = ["None (use uploaded image)"] + [
                f"{s['class_id']} — {s['class_name']}" for s in samples
            ]
            chosen_sample = st.selectbox(
                "Fashion-MNIST Test Samples (10 Categories)",
                options=sample_options,
                key="sample_choice",
            )
            if uploaded_file is None and chosen_sample != "None (use uploaded image)":
                sample_idx = sample_options.index(chosen_sample) - 1
                image_bytes = samples[sample_idx]["png_bytes"]
                image_source_label = f"Sample Test Image (True label: {samples[sample_idx]['class_name']})"
        else:
            st.info("Sample gallery unavailable offline until Fashion-MNIST is cached.")

    if image_bytes is not None:
        st.button(
            "🔄 Clear / Reset Selection",
            use_container_width=False,
            on_click=_reset_selection,
        )

    if image_bytes is None:
        st.info(
            "👆 Upload a clothing image or select a sample from the Fashion-MNIST test gallery to classify it."
        )
        return

    st.markdown("---")
    try:
        result = predict_fashion_item(
            model=model,
            image_source=image_bytes,
            invert=invert_bg,
            top_k=3,
        )
    except ValueError as exc:
        st.error(f"Invalid image input: {exc}")
        return
    except Exception:
        st.error("Prediction failed due to an unexpected processing error. Please try another image.")
        return

    st.caption(f"Source: **{image_source_label}** | Model: **{selected_info['label']}**")

    # Previews + Top-1 / Top-3 Results
    prev_col1, prev_col2, res_col = st.columns([1.0, 1.0, 1.4], gap="large")

    with prev_col1:
        st.markdown("**Original Image**")
        st.image(result["original_image"], use_container_width=True)

    with prev_col2:
        st.markdown("**Preprocessed (28×28 Grayscale)**")
        preview_uint8 = np.clip(result["preprocessed_image"] * 255.0, 0, 255).astype(np.uint8)
        preview_display = Image.fromarray(preview_uint8, mode="L").resize(
            (224, 224), resample=getattr(Image, "Resampling", Image).NEAREST
        )
        st.image(preview_display, caption="Normalized [0.0, 1.0] float32", use_container_width=True)

    with res_col:
        st.markdown("### 🎯 Prediction Result")
        st.metric(
            label="Top-1 Predicted Category",
            value=f"{result['predicted_class']} (Class {result['predicted_class_id']})",
            delta=f"{result['confidence'] * 100:.2f}% confidence",
        )
        st.caption(f"Inference time: `{result['inference_ms']:.2f} ms`")

        st.markdown("#### 🏆 Top-3 Predictions")
        for item in result["top_k"]:
            pct = item["confidence"] * 100.0
            st.write(f"**#{item['rank']} {item['class_name']}** (`Class {item['class_id']}`) — `{pct:.2f}%`")
            st.progress(min(max(item["confidence"], 0.0), 1.0))

    st.markdown("---")
    _render_probability_chart(result["probabilities"])


def _render_evaluation_dashboard() -> None:
    """
    Renders the Phase 8 held-out test set evaluation dashboard using actual
    recorded metrics and saved evaluation figures.
    """
    st.subheader("📊 Phase 8 Held-Out Test Set Evaluation (10,000 Unseen Images)")
    st.caption(
        "Metrics below are recorded from Phase 8 evaluation on the strictly held-out "
        "10,000-image Fashion-MNIST test split (`reports/evaluation/EVALUATION_REPORT.md`)."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("CNN Test Accuracy", "91.82%", delta="+3.44% vs DNN")
    m2.metric("DNN Test Accuracy", "88.38%")
    m3.metric("CNN Macro F1-Score", "91.83%", delta="+3.38% vs DNN")
    m4.metric("CNN Test Loss", "0.2589", delta="-0.0743 vs DNN")

    comparison_df = pd.DataFrame(
        [
            {
                "Model": "DNN (FashionMNIST_DNN)",
                "Test Accuracy": "88.38%",
                "Test Loss": "0.3332",
                "Macro Precision": "88.69%",
                "Macro Recall": "88.38%",
                "Macro F1": "88.45%",
                "Parameters": "567,434",
                "10k Inference Time": "0.643 s",
            },
            {
                "Model": "CNN (FashionMNIST_CNN)",
                "Test Accuracy": "91.82%",
                "Test Loss": "0.2589",
                "Macro Precision": "91.88%",
                "Macro Recall": "91.82%",
                "Macro F1": "91.83%",
                "Parameters": "225,034",
                "10k Inference Time": "1.769 s",
            },
        ]
    )
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    eval_dir = PROJECT_ROOT / "reports" / "evaluation"
    fig_dir = eval_dir / "figures"

    st.markdown("### Confusion Matrices (Normalized)")
    cm_col1, cm_col2 = st.columns(2)
    cnn_cm = fig_dir / "cnn_confusion_matrix_normalized.png"
    dnn_cm = fig_dir / "dnn_confusion_matrix_normalized.png"
    with cm_col1:
        if cnn_cm.is_file():
            st.image(str(cnn_cm), caption="CNN Normalized Confusion Matrix", use_container_width=True)
    with cm_col2:
        if dnn_cm.is_file():
            st.image(str(dnn_cm), caption="DNN Normalized Confusion Matrix", use_container_width=True)

    st.markdown("### Per-Class Classification Reports")
    rep_col1, rep_col2 = st.columns(2)
    cnn_csv = eval_dir / "cnn_classification_report.csv"
    dnn_csv = eval_dir / "dnn_classification_report.csv"
    with rep_col1:
        st.markdown("**CNN Per-Class Metrics**")
        if cnn_csv.is_file():
            st.dataframe(pd.read_csv(cnn_csv), use_container_width=True)
    with rep_col2:
        st.markdown("**DNN Per-Class Metrics**")
        if dnn_csv.is_file():
            st.dataframe(pd.read_csv(dnn_csv), use_container_width=True)

    acc_chart = fig_dir / "dnn_vs_cnn_accuracy.png"
    inf_chart = fig_dir / "dnn_vs_cnn_inference_time.png"
    if acc_chart.is_file() or inf_chart.is_file():
        st.markdown("### Model Comparison Charts")
        c1, c2 = st.columns(2)
        with c1:
            if acc_chart.is_file():
                st.image(str(acc_chart), caption="DNN vs CNN Test Accuracy", use_container_width=True)
        with c2:
            if inf_chart.is_file():
                st.image(str(inf_chart), caption="DNN vs CNN Inference Time", use_container_width=True)


def _render_about_tab() -> None:
    """Renders project overview, categories, and architecture explanation."""
    st.subheader("🧥 Project Overview & Architecture")
    st.markdown(
        """
This application classifies clothing and accessory images into **10 Fashion-MNIST categories**
using Deep Neural Networks (DNN) and Convolutional Neural Networks (CNN) built with **TensorFlow / Keras**.

#### Real-World Applications
- **Smart Retail:** Automated product tagging and inventory categorization.
- **E-Commerce:** Visual product search and catalog organization.

#### Preprocessing Pipeline
1. Decode uploaded image safely (`PNG`, `JPG`, `JPEG`, `WebP`) supporting RGB, RGBA, and grayscale inputs.
2. Convert to single-channel grayscale (`L`) and resize to `28 × 28`.
3. Normalize pixel values to `[0.0, 1.0]` (`float32`), matching Phase 5 training preprocessing.
4. Optionally invert brightness if the uploaded photo has a dark garment on a white background.
5. Reshape to `(1, 28, 28, 1)` for CNN or `(1, 784)` for DNN.
"""
    )

    st.markdown("#### Fashion-MNIST 10 Categories")
    cat_df = pd.DataFrame(
        [{"Class ID": i, "Category": LABEL_NAMES[i]} for i in range(len(ORDERED_CLASS_NAMES))]
    )
    st.dataframe(cat_df, use_container_width=True, hide_index=True)


def main() -> None:
    st.title("🧥 AI Fashion Image Classifier")
    st.markdown(
        "**AI Approach for Fashion Image Classification Using Neural Networks** — "
        "Upload a fashion item image or test with Fashion-MNIST samples using our trained CNN and DNN models."
    )

    available_models = discover_available_models()
    selected_info, invert_bg = _render_sidebar(available_models)

    tab_classify, tab_eval, tab_about = st.tabs(
        ["🔍 Classify Image", "📊 Phase 8 Evaluation Dashboard", "ℹ️ About & Architecture"]
    )

    with tab_classify:
        _render_classifier_tab(selected_info, invert_bg)

    with tab_eval:
        _render_evaluation_dashboard()

    with tab_about:
        _render_about_tab()


if __name__ == "__main__":
    main()

