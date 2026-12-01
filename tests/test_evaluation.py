"""
tests/test_evaluation.py — Unit Tests for Model Evaluation Module (Phase 8)
===========================================================================
Uses small synthetic arrays and tiny synthetic Keras models so tests run fast
without downloading Fashion-MNIST or requiring Phase 7 checkpoints.
"""

import os
import tempfile
import unittest
import numpy as np
import tensorflow as tf

import src.evaluation as evaluation_module
from src.evaluation import (
    calculate_evaluation_metrics,
    build_and_save_classification_report,
    compute_and_plot_confusion_matrices,
    plot_comparison_charts,
    analyze_and_plot_misclassified,
    predict_with_timing,
)


class TestEvaluationModule(unittest.TestCase):
    """Isolated unit tests for Phase 8 evaluation utilities."""

    def setUp(self):
        self.y_true = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1], dtype=np.int64)
        self.y_pred = np.array([0, 1, 2, 3, 4, 5, 0, 7, 8, 9, 0, 1], dtype=np.int64)  # 11/12 correct
        self.probs = np.full((12, 10), 0.01, dtype=np.float32)
        for i, p in enumerate(self.y_pred):
            self.probs[i, p] = 0.91
        self.x_2d = np.random.default_rng(42).uniform(0.0, 1.0, size=(12, 28, 28)).astype(np.float32)

    def test_evaluation_module_imports(self):
        """Verify public evaluation API exists."""
        for fn in (
            "load_trained_model",
            "load_test_data",
            "predict_with_timing",
            "calculate_evaluation_metrics",
            "build_and_save_classification_report",
            "compute_and_plot_confusion_matrices",
        ):
            self.assertTrue(hasattr(evaluation_module, fn))

    def test_metric_calculation(self):
        """Verify accuracy, macro/weighted precision, recall, and F1."""
        metrics = calculate_evaluation_metrics(self.y_true, self.y_pred, test_loss=0.25)
        self.assertAlmostEqual(metrics["accuracy"], 11.0 / 12.0, places=5)
        self.assertEqual(metrics["test_loss"], 0.25)
        for key in (
            "precision_macro",
            "precision_weighted",
            "recall_macro",
            "recall_weighted",
            "f1_macro",
            "f1_weighted",
        ):
            self.assertGreaterEqual(metrics[key], 0.0)
            self.assertLessEqual(metrics[key], 1.0)

    def test_predict_with_timing_on_tiny_model(self):
        """Verify prediction output shapes, probability sum, and timing dictionary."""
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(784,)),
            tf.keras.layers.Dense(10, activation="softmax"),
        ])
        x_flat = self.x_2d.reshape((12, 784))
        probs, classes, timing = predict_with_timing(model, x_flat, batch_size=4)
        self.assertEqual(probs.shape, (12, 10))
        self.assertEqual(classes.shape, (12,))
        np.testing.assert_allclose(np.sum(probs, axis=1), 1.0, atol=1e-4)
        self.assertGreaterEqual(timing["total_seconds"], 0.0)
        self.assertGreater(timing["images_per_second"], 0.0)

    def test_invalid_inputs_raise_errors(self):
        """Verify mismatched lengths and empty inputs raise ValueError."""
        with self.assertRaises(ValueError):
            calculate_evaluation_metrics(self.y_true, self.y_pred[:5])
        with self.assertRaises(ValueError):
            calculate_evaluation_metrics(np.array([]), np.array([]))

    def test_reports_confusion_matrices_and_charts_creation(self):
        """Verify CSV, Markdown, confusion matrix PNGs, comparison PNGs, and error grid creation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_p = os.path.join(tmpdir, "report.csv")
            md_p = os.path.join(tmpdir, "report.md")
            df = build_and_save_classification_report(
                self.y_true, self.y_pred, csv_path=csv_p, md_path=md_p, model_title="TestModel"
            )
            self.assertTrue(os.path.exists(csv_p))
            self.assertTrue(os.path.exists(md_p))
            self.assertIn("T-shirt/top", df.index)

            raw_cm_p = os.path.join(tmpdir, "cm.png")
            norm_cm_p = os.path.join(tmpdir, "cm_norm.png")
            cm, pairs = compute_and_plot_confusion_matrices(
                self.y_true, self.y_pred, "TestModel", raw_cm_p, norm_cm_p
            )
            self.assertEqual(cm.shape, (10, 10))
            self.assertTrue(os.path.exists(raw_cm_p))
            self.assertTrue(os.path.exists(norm_cm_p))
            self.assertEqual(pairs[0], ("Shirt", "T-shirt/top", 1))

            m_dnn = calculate_evaluation_metrics(self.y_true, self.y_pred, {"total_seconds": 0.5, "avg_ms_per_image": 0.05, "images_per_second": 20000.0})
            m_cnn = calculate_evaluation_metrics(self.y_true, self.y_true, {"total_seconds": 1.2, "avg_ms_per_image": 0.12, "images_per_second": 8333.0})
            chart_paths = plot_comparison_charts(m_dnn, m_cnn, tmpdir)
            self.assertEqual(len(chart_paths), 5)
            for p in chart_paths:
                self.assertTrue(os.path.exists(p))

            mis_p = os.path.join(tmpdir, "mis.png")
            mis_stats = analyze_and_plot_misclassified(
                self.x_2d, self.y_true, self.probs, self.y_pred, "TestModel", mis_p, num_examples=4
            )
            self.assertEqual(mis_stats["total_misclassified"], 1)
            self.assertTrue(os.path.exists(mis_p))


if __name__ == "__main__":
    unittest.main()
