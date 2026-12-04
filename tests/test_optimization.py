"""
tests/test_optimization.py — Unit Tests for Phase 9 Model Optimization
======================================================================
Tests optimized CNN construction, shape/probability validity, configuration
validation, candidate experiment recording, validation-based selection,
checkpoint saving/loading, and test-set isolation using small synthetic data.
"""

import os
import inspect
import tempfile
import unittest
import numpy as np
import tensorflow as tf

import src.optimization as opt_module
from src.model_cnn_optimized import (
    build_optimized_cnn_model,
    verify_optimized_cnn_forward_pass,
)
from src.optimization import (
    OptimizationCandidate,
    get_default_candidates,
    promote_best_checkpoint,
    run_candidate_experiment,
    save_optimization_outputs,
    select_best_candidate,
)


class TestModelOptimization(unittest.TestCase):
    """Fast, isolated unit tests for Phase 9 optimization."""

    def setUp(self):
        rng = np.random.default_rng(42)
        self.x_train = rng.uniform(0.0, 1.0, size=(24, 28, 28, 1)).astype(np.float32)
        self.x_val = rng.uniform(0.0, 1.0, size=(8, 28, 28, 1)).astype(np.float32)
        self.y_train = rng.integers(0, 10, size=(24,), dtype=np.int64)
        self.y_val = rng.integers(0, 10, size=(8,), dtype=np.int64)

    def test_optimized_cnn_builds_with_options(self):
        """Verify BatchNorm, Dropout, Augmentation, and Optimizers build cleanly."""
        model = build_optimized_cnn_model(
            use_batch_norm=True,
            dense_dropout_rate=0.3,
            conv_dropout_rate=0.2,
            use_augmentation=True,
            optimizer_name="rmsprop",
            learning_rate=0.0005,
        )
        layer_types = [type(layer) for layer in model.layers]
        self.assertIn(tf.keras.layers.BatchNormalization, layer_types)
        self.assertIn(tf.keras.layers.Dropout, layer_types)
        self.assertIn(tf.keras.layers.RandomRotation, layer_types)
        self.assertIn(tf.keras.layers.RandomTranslation, layer_types)
        self.assertEqual(model.input_shape, (None, 28, 28, 1))
        self.assertEqual(model.output_shape, (None, 10))

    def test_forward_pass_shape_finite_and_softmax_sum(self):
        """Verify output shape (batch_size, 10), finite values, and prob sum ~ 1."""
        model = build_optimized_cnn_model(use_batch_norm=True, use_augmentation=False)
        shape, prob_sum, is_finite = verify_optimized_cnn_forward_pass(model, batch_size=5)
        self.assertEqual(shape, (5, 10))
        self.assertTrue(is_finite)
        self.assertAlmostEqual(prob_sum, 1.0, places=4)

    def test_invalid_configurations_raise_value_error(self):
        """Verify invalid hyperparameters raise ValueError."""
        with self.assertRaises(ValueError):
            build_optimized_cnn_model(input_shape=(28, 28))
        with self.assertRaises(ValueError):
            build_optimized_cnn_model(num_classes=1)
        with self.assertRaises(ValueError):
            build_optimized_cnn_model(learning_rate=0.0)
        with self.assertRaises(ValueError):
            build_optimized_cnn_model(dense_dropout_rate=1.0)
        with self.assertRaises(ValueError):
            build_optimized_cnn_model(conv_dropout_rate=-0.1)
        with self.assertRaises(ValueError):
            build_optimized_cnn_model(optimizer_name="adagrad")

        bad_cand = OptimizationCandidate(name="", description="invalid")
        with self.assertRaises(ValueError):
            bad_cand.validate()

    def test_default_candidates_are_valid(self):
        """Verify default candidate list has 4-6 valid candidates."""
        cands = get_default_candidates()
        self.assertGreaterEqual(len(cands), 4)
        self.assertLessEqual(len(cands), 6)
        for cand in cands:
            cand.validate()

    def test_experiment_recording_selection_and_checkpoint_promotion(self):
        """Verify synthetic training, metric recording, selection, and checkpoint loading."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = os.path.join(tmpdir, "ckpts")
            hist_dir = os.path.join(tmpdir, "hist")
            reports_dir = os.path.join(tmpdir, "reports")

            c1 = OptimizationCandidate(
                name="test_cand_1",
                description="Test candidate 1",
                dense_dropout_rate=0.2,
                learning_rate=0.001,
            )
            res1 = run_candidate_experiment(
                candidate=c1,
                x_train=self.x_train,
                y_train=self.y_train,
                x_val=self.x_val,
                y_val=self.y_val,
                checkpoint_dir=ckpt_dir,
                history_dir=hist_dir,
                epochs=2,
                batch_size=8,
                verbose=0,
            )
            self.assertTrue(os.path.exists(res1["checkpoint_path"]))
            self.assertTrue(os.path.exists(res1["history_csv_path"]))
            self.assertIn("best_val_accuracy", res1)
            self.assertIn("best_val_loss", res1)

            # Synthetic second result with higher validation accuracy for deterministic selection test
            res2 = dict(res1)
            res2["name"] = "test_cand_2"
            res2["best_val_accuracy"] = 0.99
            res2["best_val_loss"] = 0.05
            res2["train_val_gap"] = 0.01

            best, reason = select_best_candidate([res1, res2])
            self.assertEqual(best["name"], "test_cand_2")
            self.assertIn("test_cand_2", reason)

            target_ckpt = os.path.join(tmpdir, "cnn_optimized_best.keras")
            target_final = os.path.join(tmpdir, "cnn_optimized_model.keras")
            shape, prob_sum, is_finite = promote_best_checkpoint(
                res1,
                target_checkpoint_path=target_ckpt,
                target_final_model_path=target_final,
            )
            self.assertEqual(shape, (4, 10))
            self.assertTrue(is_finite)
            self.assertAlmostEqual(prob_sum, 1.0, places=4)
            self.assertTrue(os.path.exists(target_ckpt))

            artifacts = save_optimization_outputs(
                results=[res1],
                best_result=res1,
                selection_reason=reason,
                reports_dir=reports_dir,
            )
            for path in artifacts.values():
                self.assertTrue(os.path.exists(path), f"Missing artifact: {path}")

    def test_test_set_isolation_in_optimization_module(self):
        """Verify optimization module never references test data arrays."""
        source = inspect.getsource(opt_module)
        self.assertNotIn("x_test", source)
        self.assertNotIn("y_test", source)


if __name__ == "__main__":
    unittest.main()
