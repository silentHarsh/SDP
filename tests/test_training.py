"""
tests/test_training.py — Unit Tests for Model Training Pipeline (Phase 7)
=========================================================================
Tests training configuration validation, callback setup, and synthetic-data
training for both DNN and CNN without downloading Fashion-MNIST.
"""

import os
import tempfile
import unittest
import numpy as np
import tensorflow as tf

import src.training as training_module
from src.training import (
    validate_training_config,
    create_training_callbacks,
    train_dnn,
    train_cnn,
    save_training_history_csv,
    plot_training_curves,
)


class TestTrainingPipeline(unittest.TestCase):
    """Fast, isolated unit tests using tiny synthetic arrays."""

    def setUp(self):
        rng = np.random.default_rng(42)
        self.x_train_dnn = rng.uniform(0.0, 1.0, size=(24, 784)).astype(np.float32)
        self.x_val_dnn = rng.uniform(0.0, 1.0, size=(8, 784)).astype(np.float32)
        self.x_train_cnn = rng.uniform(0.0, 1.0, size=(24, 28, 28, 1)).astype(np.float32)
        self.x_val_cnn = rng.uniform(0.0, 1.0, size=(8, 28, 28, 1)).astype(np.float32)
        self.y_train = rng.integers(0, 10, size=(24,), dtype=np.int64)
        self.y_val = rng.integers(0, 10, size=(8,), dtype=np.int64)

    def test_training_module_imports(self):
        """Verify training module exposes expected public API."""
        self.assertTrue(hasattr(training_module, "train_dnn"))
        self.assertTrue(hasattr(training_module, "train_cnn"))
        self.assertTrue(hasattr(training_module, "create_training_callbacks"))

    def test_config_validation_rejects_invalid_values(self):
        """Verify invalid epochs, batch sizes, learning rates, and seeds raise ValueError."""
        validate_training_config(epochs=5, batch_size=32, learning_rate=0.001, seed=42)

        with self.assertRaises(ValueError):
            validate_training_config(epochs=0, batch_size=32, learning_rate=0.001, seed=42)
        with self.assertRaises(ValueError):
            validate_training_config(epochs=-3, batch_size=32, learning_rate=0.001, seed=42)
        with self.assertRaises(ValueError):
            validate_training_config(epochs=5, batch_size=0, learning_rate=0.001, seed=42)
        with self.assertRaises(ValueError):
            validate_training_config(epochs=5, batch_size=-16, learning_rate=0.001, seed=42)
        with self.assertRaises(ValueError):
            validate_training_config(epochs=5, batch_size=32, learning_rate=0.0, seed=42)
        with self.assertRaises(ValueError):
            validate_training_config(epochs=5, batch_size=32, learning_rate=0.001, seed=-1)

    def test_callbacks_creation(self):
        """Verify EarlyStopping, ModelCheckpoint, and ReduceLROnPlateau are configured."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "test_best.keras")
            callbacks = create_training_callbacks(checkpoint_path=ckpt_path)

            types = [type(cb) for cb in callbacks]
            self.assertIn(tf.keras.callbacks.EarlyStopping, types)
            self.assertIn(tf.keras.callbacks.ModelCheckpoint, types)
            self.assertIn(tf.keras.callbacks.ReduceLROnPlateau, types)

            early_stop = next(cb for cb in callbacks if isinstance(cb, tf.keras.callbacks.EarlyStopping))
            self.assertEqual(early_stop.monitor, "val_loss")
            self.assertEqual(early_stop.patience, 5)
            self.assertTrue(early_stop.restore_best_weights)

            reduce_lr = next(cb for cb in callbacks if isinstance(cb, tf.keras.callbacks.ReduceLROnPlateau))
            self.assertEqual(reduce_lr.monitor, "val_loss")
            self.assertEqual(reduce_lr.factor, 0.5)
            self.assertEqual(reduce_lr.patience, 3)

    def test_train_dnn_synthetic_and_checkpoint(self):
        """Verify DNN trains on synthetic data, creates checkpoint, and returns expected history."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = os.path.join(tmpdir, "dnn_best.keras")
            model, results = train_dnn(
                self.x_train_dnn,
                self.y_train,
                self.x_val_dnn,
                self.y_val,
                epochs=2,
                batch_size=8,
                seed=42,
                checkpoint_path=ckpt,
                verbose=0,
            )
            self.assertIsInstance(model, tf.keras.Model)
            self.assertTrue(os.path.exists(ckpt))
            self.assertEqual(results["epochs_completed"], 2)
            for key in ("loss", "accuracy", "val_loss", "val_accuracy"):
                self.assertIn(key, results["history"])
                self.assertEqual(len(results["history"][key]), 2)

    def test_train_cnn_synthetic_and_artifacts(self):
        """Verify CNN trains on synthetic data, saves checkpoint, CSV, and PNG plots."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = os.path.join(tmpdir, "cnn_best.keras")
            csv_path = os.path.join(tmpdir, "cnn_history.csv")
            acc_png = os.path.join(tmpdir, "cnn_acc.png")
            loss_png = os.path.join(tmpdir, "cnn_loss.png")

            model, results = train_cnn(
                self.x_train_cnn,
                self.y_train,
                self.x_val_cnn,
                self.y_val,
                epochs=2,
                batch_size=8,
                seed=42,
                checkpoint_path=ckpt,
                verbose=0,
            )
            self.assertIsInstance(model, tf.keras.Model)
            self.assertTrue(os.path.exists(ckpt))
            self.assertGreaterEqual(results["best_val_accuracy"], 0.0)
            self.assertLessEqual(results["best_val_accuracy"], 1.0)

            save_training_history_csv(results["history"], csv_path)
            self.assertTrue(os.path.exists(csv_path))

            plot_training_curves(results["history"], "CNN Test", acc_png, loss_png)
            self.assertTrue(os.path.exists(acc_png))
            self.assertTrue(os.path.exists(loss_png))


if __name__ == "__main__":
    unittest.main()
