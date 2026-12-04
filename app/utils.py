"""
app/utils.py — Streamlit Application Utilities (Phase 10)
=======================================================
Project: AI Approach for Fashion Image Classification Using Neural Networks
Phase: Phase 10 — Frontend & Backend Development

Provides relative-path model discovery, cached TensorFlow/Keras model loading,
safe PIL image decoding/validation, Fashion-MNIST 28x28 grayscale preprocessing,
and inference helpers for app/app.py.

Compatible with:
- Phase 7/8 baseline models: cnn_best.keras, cnn_model.keras, dnn_best.keras, dnn_model.keras
- Future Phase 9 optimized models: cnn_optimised_best.keras, cnn_optimised.keras, cnn_optimized.keras
"""

import io
import os
import sys
import time
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

# Suppress TensorFlow C++ startup noise before importing TensorFlow
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st
import tensorflow as tf

# Ensure project root is importable when running `streamlit run app/app.py`
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.data_loader import LABEL_NAMES
except ImportError:
    LABEL_NAMES = {
        0: "T-shirt/top",
        1: "Trouser",
        2: "Pullover",
        3: "Dress",
        4: "Coat",
        5: "Sandal",
        6: "Shirt",
        7: "Sneaker",
        8: "Bag",
        9: "Ankle boot",
    }

ORDERED_CLASS_NAMES: List[str] = [LABEL_NAMES[i] for i in range(10)]
TARGET_IMAGE_SIZE: Tuple[int, int] = (28, 28)
SUPPORTED_EXTENSIONS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")
MAX_IMAGE_BYTES: int = 15 * 1024 * 1024  # 15 MB safety limit

# Ordered candidate definitions for model discovery (relative to models/)
MODEL_CATALOG: List[Dict[str, Any]] = [
    {
        "key": "cnn_optimized",
        "label": "CNN (Phase 9 Optimized)",
        "model_type": "cnn",
        "candidates": [
            os.path.join("checkpoints", "cnn_optimised_best.keras"),
            os.path.join("checkpoints", "cnn_optimized_best.keras"),
            "cnn_optimised.keras",
            "cnn_optimized.keras",
            "cnn_optimised.h5",
            "cnn_optimized.h5",
        ],
    },
    {
        "key": "cnn_baseline",
        "label": "CNN (Baseline — Phase 7/8)",
        "model_type": "cnn",
        "candidates": [
            os.path.join("checkpoints", "cnn_best.keras"),
            "cnn_model.keras",
            "cnn_model.h5",
        ],
    },
    {
        "key": "dnn_baseline",
        "label": "DNN (Baseline — Phase 7/8)",
        "model_type": "dnn",
        "candidates": [
            os.path.join("checkpoints", "dnn_best.keras"),
            "dnn_model.keras",
            "dnn_model.h5",
        ],
    },
]


def get_models_dir(models_dir: Optional[Union[str, Path]] = None) -> Path:
    """Returns the resolved models directory using relative path resolution."""
    if models_dir is not None:
        return Path(models_dir).resolve()
    return (PROJECT_ROOT / "models").resolve()


def discover_available_models(
    models_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Discovers available trained Keras models inside `models/` using relative paths.

    Checks for Phase 9 optimized CNN models (when present) as well as Phase 7/8
    baseline CNN and DNN models (`cnn_best.keras`, `cnn_model.keras`,
    `dnn_best.keras`, `dnn_model.keras`).

    Returns:
        Dictionary keyed by model key (e.g. 'cnn_baseline', 'dnn_baseline')
        containing 'key', 'label', 'model_type', and 'path' (str).
    """
    base_dir = get_models_dir(models_dir)
    discovered: Dict[str, Dict[str, Any]] = {}

    if not base_dir.exists():
        return discovered

    for spec in MODEL_CATALOG:
        for rel_candidate in spec["candidates"]:
            candidate_path = base_dir / rel_candidate
            if candidate_path.is_file() and candidate_path.stat().st_size > 0:
                discovered[spec["key"]] = {
                    "key": spec["key"],
                    "label": spec["label"],
                    "model_type": spec["model_type"],
                    "path": str(candidate_path),
                    "filename": candidate_path.name,
                }
                break

    return discovered


def load_keras_model(model_path: Union[str, Path]) -> tf.keras.Model:
    """
    Loads and validates a saved Keras model from disk without caching.

    Raises:
        FileNotFoundError: If the model file does not exist.
        ValueError: If the file cannot be loaded or has invalid input/output shapes.
    """
    resolved = Path(model_path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Model file '{resolved.name}' was not found. "
            "Run `python scripts/train_models.py` or `scripts/optimize_models.py` to generate it."
        )

    try:
        model = tf.keras.models.load_model(str(resolved))
    except Exception as exc:
        raise ValueError(f"Failed to load Keras model '{resolved.name}'.") from exc

    input_shape = tuple(model.input_shape[1:])
    output_shape = tuple(model.output_shape[1:])
    if input_shape not in ((28, 28, 1), (784,)):
        raise ValueError(
            f"Unsupported model input shape {input_shape} in '{resolved.name}'. "
            "Expected (28, 28, 1) for CNN or (784,) for DNN."
        )
    if output_shape != (10,):
        raise ValueError(
            f"Unsupported model output shape {output_shape} in '{resolved.name}'. Expected (10,)."
        )

    return model


@st.cache_resource(show_spinner=False)
def load_cached_model(model_path: str) -> tf.keras.Model:
    """
    Loads and caches a Keras model in Streamlit memory so weights are loaded
    only once per model path across user interactions.
    """
    return load_keras_model(model_path)


def decode_image(
    image_source: Union[bytes, bytearray, BinaryIO, Image.Image, str, Path],
) -> Image.Image:
    """
    Safely decodes and validates an uploaded image or file into a PIL Image.

    Supports bytes, file-like objects (e.g., Streamlit UploadedFile), file paths,
    and existing PIL.Image.Image instances.

    Raises:
        ValueError: If the input is empty, oversized, corrupted, or not a valid image.
    """
    if image_source is None:
        raise ValueError("No image was provided. Please upload a valid PNG, JPG, or WebP image.")

    if isinstance(image_source, Image.Image):
        img = image_source.copy()
        img.load()
        return img

    try:
        if isinstance(image_source, (str, Path)):
            path = Path(image_source)
            if not path.is_file():
                raise ValueError(f"Image file '{path.name}' does not exist.")
            if path.stat().st_size == 0:
                raise ValueError("Uploaded image file is empty (0 bytes).")
            if path.stat().st_size > MAX_IMAGE_BYTES:
                raise ValueError("Image file exceeds the 15 MB size limit.")
            with Image.open(path) as opened:
                opened.load()
                return ImageOps.exif_transpose(opened)

        if isinstance(image_source, (bytes, bytearray)):
            raw_bytes = bytes(image_source)
        elif hasattr(image_source, "read"):
            if hasattr(image_source, "seek"):
                image_source.seek(0)
            raw_bytes = image_source.read()
            if hasattr(image_source, "seek"):
                image_source.seek(0)
        else:
            raise ValueError(f"Unsupported image input type: {type(image_source).__name__}.")

        if not raw_bytes:
            raise ValueError("Uploaded image file is empty (0 bytes).")
        if len(raw_bytes) > MAX_IMAGE_BYTES:
            raise ValueError("Uploaded image exceeds the 15 MB size limit.")

        with Image.open(io.BytesIO(raw_bytes)) as opened:
            opened.load()
            return ImageOps.exif_transpose(opened)

    except ValueError:
        raise
    except Image.DecompressionBombError as exc:
        raise ValueError(
            "Uploaded image dimensions are too large to process safely."
        ) from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            "Unable to decode the uploaded file as an image. "
            "Please upload a valid PNG, JPG, JPEG, or WebP file."
        ) from exc


def _to_grayscale_28x28(pil_image: Image.Image) -> Image.Image:
    """
    Converts RGB, RGBA, palette, or grayscale PIL images into a 28x28 grayscale
    ('L') image, compositing alpha transparency onto a black background to match
    Fashion-MNIST conventions.
    """
    if pil_image.width <= 0 or pil_image.height <= 0:
        raise ValueError("Image dimensions must be positive.")

    if pil_image.mode in ("RGBA", "LA") or (
        pil_image.mode == "P" and "transparency" in pil_image.info
    ):
        rgba = pil_image.convert("RGBA")
        black_bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        composited = Image.alpha_composite(black_bg, rgba)
        gray = composited.convert("L")
    else:
        gray = pil_image.convert("L")

    resample = getattr(Image, "Resampling", Image).LANCZOS
    return gray.resize(TARGET_IMAGE_SIZE, resample=resample)


def preprocess_image(
    image_source: Union[bytes, bytearray, BinaryIO, Image.Image, str, Path],
    model_type: str = "cnn",
    invert: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Image.Image]:
    """
    Decodes and preprocesses an image into a model-ready float32 tensor
    normalized to [0.0, 1.0], matching the Phase 5 training pipeline.

    Args:
        image_source: Uploaded file, bytes, path, or PIL Image.
        model_type: 'cnn' for shape (1, 28, 28, 1) or 'dnn' for shape (1, 784).
        invert: If True, applies 1.0 - pixel_value (useful for dark garments on
                bright white backgrounds, since Fashion-MNIST uses dark backgrounds).
                Never applied automatically without user toggle.

    Returns:
        Tuple of:
        - model_input: np.ndarray of shape (1, 28, 28, 1) or (1, 784), dtype float32
        - preview_2d: np.ndarray of shape (28, 28), dtype float32 in [0.0, 1.0]
        - original_pil: Decoded PIL.Image.Image for display
    """
    normalized_type = model_type.strip().lower()
    if normalized_type not in ("cnn", "dnn"):
        raise ValueError(f"Invalid model_type '{model_type}'. Expected 'cnn' or 'dnn'.")

    original_pil = decode_image(image_source)
    gray_28 = _to_grayscale_28x28(original_pil)

    arr_2d = np.asarray(gray_28, dtype=np.float32) / 255.0
    arr_2d = np.clip(arr_2d, 0.0, 1.0).astype(np.float32)

    if invert:
        arr_2d = (1.0 - arr_2d).astype(np.float32)

    if normalized_type == "cnn":
        model_input = arr_2d.reshape(1, 28, 28, 1)
    else:
        model_input = arr_2d.reshape(1, 784)

    return model_input, arr_2d, original_pil


def infer_model_type(model: tf.keras.Model) -> str:
    """Infers 'cnn' or 'dnn' from a loaded Keras model's input shape."""
    input_shape = tuple(model.input_shape[1:])
    if input_shape == (28, 28, 1):
        return "cnn"
    if input_shape == (784,):
        return "dnn"
    raise ValueError(
        f"Unexpected model input shape {input_shape}. Expected (28, 28, 1) or (784,)."
    )


def predict_fashion_item(
    model: tf.keras.Model,
    image_source: Union[bytes, bytearray, BinaryIO, Image.Image, str, Path],
    invert: bool = False,
    top_k: int = 3,
) -> Dict[str, Any]:
    """
    Runs end-to-end preprocessing and inference on a single fashion image.

    Args:
        model: Loaded Keras model (CNN or DNN).
        image_source: Uploaded file, bytes, path, or PIL Image.
        invert: Optional background inversion flag (default False).
        top_k: Number of top predictions to include (default 3).

    Returns:
        Dictionary containing:
        - predicted_class_id (int)
        - predicted_class (str)
        - confidence (float in [0.0, 1.0])
        - probabilities (Dict[str, float] for all 10 classes)
        - top_k (List[Dict[str, Any]] sorted descending by probability)
        - preprocessed_image (np.ndarray of shape (28, 28), float32)
        - original_image (PIL.Image.Image)
        - model_type (str: 'cnn' or 'dnn')
        - inference_ms (float)
    """
    if model is None:
        raise ValueError("Model is not loaded.")
    if top_k < 1 or top_k > len(ORDERED_CLASS_NAMES):
        raise ValueError(f"top_k must be between 1 and {len(ORDERED_CLASS_NAMES)}, got {top_k}.")

    model_type = infer_model_type(model)
    model_input, preview_2d, original_pil = preprocess_image(
        image_source=image_source,
        model_type=model_type,
        invert=invert,
    )

    t0 = time.perf_counter()
    raw_preds = model(model_input, training=False).numpy()
    inference_ms = (time.perf_counter() - t0) * 1000.0

    if raw_preds.shape != (1, 10) or not np.all(np.isfinite(raw_preds)):
        raise ValueError(f"Model produced invalid prediction output shape={raw_preds.shape}.")

    probs = raw_preds[0].astype(np.float64)
    prob_sum = float(np.sum(probs))
    if prob_sum <= 0.0:
        raise ValueError("Model returned zero probability mass across all classes.")
    probs = probs / prob_sum

    sorted_indices = np.argsort(probs)[::-1]
    best_idx = int(sorted_indices[0])

    top_k_list: List[Dict[str, Any]] = [
        {
            "rank": rank + 1,
            "class_id": int(idx),
            "class_name": LABEL_NAMES[int(idx)],
            "confidence": float(probs[int(idx)]),
        }
        for rank, idx in enumerate(sorted_indices[:top_k])
    ]

    probabilities_map: Dict[str, float] = {
        LABEL_NAMES[i]: float(probs[i]) for i in range(len(ORDERED_CLASS_NAMES))
    }

    return {
        "predicted_class_id": best_idx,
        "predicted_class": LABEL_NAMES[best_idx],
        "confidence": float(probs[best_idx]),
        "probabilities": probabilities_map,
        "top_k": top_k_list,
        "preprocessed_image": preview_2d,
        "original_image": original_pil,
        "model_type": model_type,
        "inference_ms": float(inference_ms),
    }
