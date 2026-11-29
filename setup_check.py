"""
setup_check.py — Environment Verification Script
=================================================
AI Approach for Fashion Image Classification Using Neural Networks
Phase 2: Environment and Technology Setup

This script verifies that every required library is correctly installed
and that TensorFlow can build and execute a simple neural network.

Run with:
    python setup_check.py           (global Python)
    .venv\\Scripts\\python setup_check.py   (virtual env — recommended)

A clear PASS/FAIL report is printed at the end.
"""

import sys
import os

# Suppress TensorFlow startup noise for cleaner output
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# ─────────────────────────────────────────────────────────────────────────────
# Colour helpers (works on Windows 10+ terminal and VS Code)
# ─────────────────────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

PASS = f"{GREEN}✅ PASS{RESET}"
FAIL = f"{RED}❌ FAIL{RESET}"
INFO = f"{CYAN}ℹ  INFO{RESET}"

results = []   # list of (label, passed: bool, detail)


def check(label, fn):
    """Run fn(), record PASS/FAIL, print result."""
    try:
        detail = fn()
        results.append((label, True, detail))
        print(f"  {PASS}  {label:<35} {detail}")
    except Exception as exc:
        results.append((label, False, str(exc)))
        print(f"  {FAIL}  {label:<35} {RED}{exc}{RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# Section 1 — Python
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{BOLD}{CYAN}{'='*60}{RESET}")
print(f"{BOLD}{CYAN}  SDP Project — Environment Verification{RESET}")
print(f"{BOLD}{CYAN}  AI Fashion Image Classifier — Phase 2{RESET}")
print(f"{BOLD}{CYAN}{'='*60}{RESET}\n")

print(f"{BOLD}[ 1 ] Python Environment{RESET}")
check(
    "Python version",
    lambda: f"{sys.version.split()[0]}  (executable: {sys.executable})"
)
check(
    "Python >= 3.10",
    lambda: (
        "OK" if sys.version_info >= (3, 10)
        else (_ for _ in ()).throw(RuntimeError(f"Need >= 3.10, got {sys.version_info[:2]}"))
    )
)

# ─────────────────────────────────────────────────────────────────────────────
# Section 2 — Core Libraries
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{BOLD}[ 2 ] Core Libraries{RESET}")

def _numpy():
    import numpy as np
    arr = np.zeros((3, 3))          # basic sanity operation
    assert arr.shape == (3, 3)
    return f"v{np.__version__}"

def _pandas():
    import pandas as pd
    df = pd.DataFrame({"x": [1, 2]})
    assert len(df) == 2
    return f"v{pd.__version__}"

def _matplotlib():
    import matplotlib
    matplotlib.use("Agg")           # non-interactive backend (no popup needed)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3])
    plt.close(fig)
    return f"v{matplotlib.__version__}"

def _seaborn():
    import seaborn as sns
    return f"v{sns.__version__}"

def _sklearn():
    from sklearn.metrics import accuracy_score
    assert accuracy_score([0, 1], [0, 1]) == 1.0
    return f"v{__import__('sklearn').__version__}"

check("NumPy",         _numpy)
check("Pandas",        _pandas)
check("Matplotlib",    _matplotlib)
check("Seaborn",       _seaborn)
check("Scikit-learn",  _sklearn)

# ─────────────────────────────────────────────────────────────────────────────
# Section 3 — TensorFlow / Keras
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{BOLD}[ 3 ] TensorFlow / Keras{RESET}")

def _tensorflow_import():
    import tensorflow as tf
    return f"v{tf.__version__}"

def _keras_import():
    import keras
    return f"v{keras.__version__}"

def _cpu_device():
    import tensorflow as tf
    devices = tf.config.list_physical_devices("CPU")
    if not devices:
        raise RuntimeError("No CPU device found — TensorFlow cannot run!")
    return f"{len(devices)} CPU device(s) detected: {devices[0].name}"

def _gpu_check():
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    # GPU is optional — just report status, never fail on this
    return f"{len(gpus)} GPU(s) found (CPU-only mode is expected on Windows)"

check("TensorFlow import",  _tensorflow_import)
check("Keras import",       _keras_import)
check("CPU device present", _cpu_device)
check("GPU status (info)",  _gpu_check)

# ─────────────────────────────────────────────────────────────────────────────
# Section 4 — Neural Network Forward Pass
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{BOLD}[ 4 ] TensorFlow Neural Network Forward Pass{RESET}")
print(f"  {INFO}  Building a tiny neural network and running one forward pass...")

def _build_and_run():
    """
    Build a small DNN that resembles the Phase 6 architecture:
      Input  → Dense(16, ReLU) → Dense(10, Softmax)
    
    Why this test?
      If TensorFlow can build, compile, and run a network here,
      it will work for the full Fashion-MNIST models in Phase 6–7.
    
    Input shape: (1, 784) — matches a flattened 28×28 Fashion-MNIST image.
    Output shape: (1, 10)  — one probability per class.
    """
    import tensorflow as tf
    import numpy as np

    # 1. Create a fake image (all zeros) with the same shape as one Fashion-MNIST sample
    fake_image = np.zeros((1, 784), dtype=np.float32)

    # 2. Build a small Sequential neural network
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(16, activation="relu",    input_shape=(784,), name="hidden"),
        tf.keras.layers.Dense(10, activation="softmax", name="output")
    ], name="SDP_SanityCheck")

    # 3. Compile the model (choose optimizer, loss, metric)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # 4. Run a forward pass (predict on the fake image)
    output = model(fake_image, training=False)

    # 5. Verify output properties
    assert output.shape == (1, 10), f"Expected (1,10), got {output.shape}"
    prob_sum = float(tf.reduce_sum(output).numpy())
    assert abs(prob_sum - 1.0) < 1e-5, f"Softmax probabilities must sum to ~1.0, got {prob_sum}"

    return (
        f"Output shape: {tuple(output.shape)} | "
        f"Prob sum: {prob_sum:.6f} | "
        f"Params: {model.count_params():,}"
    )

check("Build Sequential model",    _build_and_run)

def _model_summary():
    """Print model summary separately so it's visible in the report."""
    import tensorflow as tf
    import io
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(16, activation="relu",    input_shape=(784,)),
        tf.keras.layers.Dense(10, activation="softmax")
    ])
    buf = io.StringIO()
    model.summary(print_fn=lambda x: buf.write(x + "\n"))
    summary_lines = buf.getvalue().strip().split("\n")
    return f"Model has {model.count_params():,} trainable parameters"

check("Model parameter count",     _model_summary)

# ─────────────────────────────────────────────────────────────────────────────
# Section 5 — Application Libraries
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{BOLD}[ 5 ] Application Libraries{RESET}")

def _streamlit():
    import streamlit
    return f"v{streamlit.__version__}"

def _pillow():
    from PIL import Image
    import io
    # Create a tiny 28x28 grayscale image (Fashion-MNIST size)
    img = Image.new("L", (28, 28), color=128)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    assert buf.tell() > 0
    return f"v{Image.__version__ if hasattr(Image, '__version__') else __import__('PIL').__version__}"

check("Streamlit",   _streamlit)
check("Pillow",      _pillow)

# ─────────────────────────────────────────────────────────────────────────────
# Section 6 — JupyterLab
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{BOLD}[ 6 ] JupyterLab{RESET}")

def _jupyterlab():
    import jupyterlab
    return f"v{jupyterlab.__version__}"

def _ipykernel():
    import ipykernel
    return f"v{ipykernel.__version__}"

check("JupyterLab",  _jupyterlab)
check("ipykernel",   _ipykernel)

# ─────────────────────────────────────────────────────────────────────────────
# Final Report
# ─────────────────────────────────────────────────────────────────────────────
passed = sum(1 for _, ok, _ in results if ok)
failed = sum(1 for _, ok, _ in results if not ok)
total  = len(results)

print(f"\n{BOLD}{CYAN}{'='*60}{RESET}")
print(f"{BOLD}  SETUP VERIFICATION REPORT{RESET}")
print(f"{BOLD}{CYAN}{'='*60}{RESET}")
print(f"  Total checks : {total}")
print(f"  {GREEN}Passed{RESET}       : {passed}")
if failed:
    print(f"  {RED}Failed{RESET}       : {failed}")
    print(f"\n{RED}  ⚠  Some checks failed. Fix the issues above before Phase 3.{RESET}")
else:
    print(f"\n{GREEN}{BOLD}  🎉 ALL CHECKS PASSED — Environment is ready for Phase 3!{RESET}")

print(f"\n{BOLD}  Python  : {sys.version.split()[0]}{RESET}")
print(f"{BOLD}  Platform: {sys.platform}{RESET}")
print(f"{BOLD}{CYAN}{'='*60}{RESET}\n")

# Exit with error code if any check failed (useful for CI)
sys.exit(0 if failed == 0 else 1)
