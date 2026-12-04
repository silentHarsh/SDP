"""
scripts/run_phase11_tests.py — Phase 11 Full Test & Benchmark Runner
=====================================================================
Runs the complete unittest suite (`tests/`), measures model loading,
preprocessing, and prediction latency for `cnn_optimized_best.keras`,
and prints a concise Phase 11 summary.
"""

import io
import os
import sys
import time
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.utils import discover_available_models, load_keras_model, predict_fashion_item, preprocess_image


def benchmark_local_pipeline() -> None:
    """Measures model loading, preprocessing, and inference latency."""
    models = discover_available_models()
    opt = models.get("cnn_optimized")
    if not opt:
        print("[WARN] Optimized model not found for benchmarking.")
        return

    t0 = time.perf_counter()
    model = load_keras_model(opt["path"])
    load_ms = (time.perf_counter() - t0) * 1000.0

    img = Image.new("RGB", (256, 256), color=(180, 180, 180))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_bytes = buf.getvalue()

    t1 = time.perf_counter()
    preprocess_image(raw_bytes, model_type="cnn")
    prep_ms = (time.perf_counter() - t1) * 1000.0

    # Warm-up + 5 timed predictions
    predict_fashion_item(model, raw_bytes)
    latencies = []
    for _ in range(5):
        res = predict_fashion_item(model, raw_bytes)
        latencies.append(res["inference_ms"])

    print("\n" + "=" * 68)
    print("PHASE 11 PERFORMANCE BENCHMARK (LOCAL CPU)")
    print("=" * 68)
    print(f"Model artifact       : {opt['filename']} ({model.name})")
    print(f"Model load time      : {load_ms:.2f} ms")
    print(f"Image preprocess time: {prep_ms:.2f} ms (256x256 RGB -> 28x28x1)")
    print(f"Mean inference time  : {np.mean(latencies):.2f} ms (5 runs)")


def main() -> int:
    loader = unittest.TestLoader()
    suite = loader.discover("tests")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    benchmark_local_pipeline()
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
