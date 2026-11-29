"""
app/streamlit_smoketest.py — Streamlit Smoke Test
==================================================
AI Approach for Fashion Image Classification Using Neural Networks
Phase 2: Environment Verification

PURPOSE:
  This is a TEMPORARY smoke-test application for Phase 2 only.
  It verifies that Streamlit works correctly in this environment.
  
  The FINAL Streamlit application (app/app.py) will be built in Phase 10.

HOW TO RUN:
  .venv\\Scripts\\python -m streamlit run app/streamlit_smoketest.py
  
  Then open your browser at http://localhost:8501
"""

import os
import sys

# Suppress TF noise in Streamlit output
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import streamlit as st

# ─── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fashion AI - Environment Test",
    page_icon="👗",
    layout="centered"
)

# ─── Title and Header ─────────────────────────────────────────────────────────
st.title("👗 Fashion AI — Environment Test")
st.subheader("AI Approach for Fashion Image Classification Using Neural Networks")
st.markdown("---")

st.info(
    "✅ **Streamlit is working correctly!**  \n"
    "This is the Phase 2 smoke-test page. The real application will be built in Phase 10."
)

# ─── Environment Information ──────────────────────────────────────────────────
st.markdown("## 🛠️ Environment Status")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Core Libraries")

    # Python version
    python_ver = sys.version.split()[0]
    st.metric("🐍 Python", python_ver)

    # NumPy
    try:
        import numpy as np
        st.metric("🔢 NumPy", np.__version__, delta="✅ OK")
    except ImportError:
        st.metric("🔢 NumPy", "Not found", delta="❌ MISSING")

    # Pandas
    try:
        import pandas as pd
        st.metric("📊 Pandas", pd.__version__, delta="✅ OK")
    except ImportError:
        st.metric("📊 Pandas", "Not found", delta="❌ MISSING")

    # Scikit-learn
    try:
        import sklearn
        st.metric("🤖 Scikit-learn", sklearn.__version__, delta="✅ OK")
    except ImportError:
        st.metric("🤖 Scikit-learn", "Not found", delta="❌ MISSING")

with col2:
    st.markdown("### ML / App Libraries")

    # TensorFlow
    try:
        import tensorflow as tf
        devices = tf.config.list_physical_devices("CPU")
        st.metric("🧠 TensorFlow", tf.__version__, delta=f"✅ CPU ({len(devices)} device)")
    except ImportError as e:
        st.metric("🧠 TensorFlow", "Not found", delta="❌ MISSING")

    # Streamlit
    st.metric("🌐 Streamlit", st.__version__, delta="✅ Running now!")

    # Matplotlib
    try:
        import matplotlib
        st.metric("📈 Matplotlib", matplotlib.__version__, delta="✅ OK")
    except ImportError:
        st.metric("📈 Matplotlib", "Not found", delta="❌ MISSING")

    # Pillow
    try:
        import PIL
        st.metric("🖼️ Pillow", PIL.__version__, delta="✅ OK")
    except ImportError:
        st.metric("🖼️ Pillow", "Not found", delta="❌ MISSING")

# ─── TensorFlow Quick Test ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("## 🧪 TensorFlow Quick Test")

try:
    import tensorflow as tf
    import numpy as np

    # Build the same tiny model as setup_check.py
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(16, activation="relu",    input_shape=(784,), name="hidden"),
        tf.keras.layers.Dense(10, activation="softmax", name="output")
    ], name="SmokeTest_Model")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")

    # Run a forward pass
    fake_input = np.zeros((1, 784), dtype=np.float32)
    output     = model(fake_input, training=False)

    st.success(
        f"✅ **Neural network forward pass successful!**  \n"
        f"- Output shape: `{tuple(output.shape)}` (1 image × 10 classes)  \n"
        f"- Probability sum: `{float(tf.reduce_sum(output).numpy()):.6f}` (should be ~1.0)  \n"
        f"- Model parameters: `{model.count_params():,}`"
    )
except Exception as e:
    st.error(f"❌ TensorFlow test failed: {e}")

# ─── Project Information ──────────────────────────────────────────────────────
st.markdown("---")
st.markdown("## 📋 Project Information")

project_info = {
    "Project": "AI Approach for Fashion Image Classification Using Neural Networks",
    "Dataset": "Fashion-MNIST (10 classes, 70,000 images)",
    "Team": "Ayush (1DS25AI018), Harsh (1DS25AI038), Kunal (1DS25AI051), Krishna (1DS25AI050)",
    "Phase": "Phase 2 — Environment Setup (COMPLETE)",
    "Repository": "https://github.com/silentHarsh/SDP",
    "Python Path": sys.executable,
}

for key, val in project_info.items():
    st.write(f"**{key}:** {val}")

# ─── Fashion Classes Preview ──────────────────────────────────────────────────
st.markdown("---")
st.markdown("## 👗 Fashion-MNIST Classes (Preview)")

classes = [
    "0 — T-shirt/Top", "1 — Trouser",  "2 — Pullover", "3 — Dress", "4 — Coat",
    "5 — Sandal",       "6 — Shirt",    "7 — Sneaker",  "8 — Bag",   "9 — Ankle Boot"
]

cols = st.columns(5)
for i, cls in enumerate(classes):
    cols[i % 5].info(cls)

st.markdown("---")
st.caption(
    "🔬 This smoke-test page is only for Phase 2 verification.  \n"
    "The full Streamlit application will be developed in Phase 10."
)
