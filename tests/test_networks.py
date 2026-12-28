"""Tests with generated checkpoints and analytically simple model paths."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from stressbench.networks import demo_weights, predict_networks, predict_scaled_mfnn


class NetworkTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "demo.npz"
        demo_weights(self.path)

    def test_demo_is_repeatable_and_keeps_inputs(self):
        x = np.array([[0.05, 1200.0, 550.0], [0.12, 3000.0, 750.0]], dtype=np.float32)
        before = x.copy()
        first = predict_networks(x, self.path)
        self.assertEqual(set(first), {"DNN", "MFNN"})
        demo_weights(self.path)
        second = predict_networks(x, self.path)
        np.testing.assert_array_equal(x, before)
        for model, prediction in first.items():
            self.assertEqual(prediction.shape, (2,))
            np.testing.assert_array_equal(prediction, second[model])

    def test_affine_paths(self):
        # Make every nonselected path zero. The low network now outputs 5 and
        # the normalized low feature becomes (5 - 2) * 2 + 1 = 7.
        with np.load(self.path, allow_pickle=False) as archive:
            arrays = {key: np.zeros_like(archive[key]) for key in archive.files
                      if not key.startswith(("low_x_", "low_y_"))}
        arrays["x_scale"][:] = [1, 100, 1000]
        arrays["y_mean"][:] = 500
        arrays["y_scale"][:] = 10
        arrays["bn_var"] = np.array([1 - 1e-5], np.float32)
        arrays["bn_weight"] = np.array([2], np.float32)
        arrays["bn_bias"] = np.array([1], np.float32)
        arrays["bn_mean"] = np.array([2], np.float32)
        arrays["low_b4"][:] = 5
        arrays["dnn_b3"][:] = -3
        # Negative values must survive the linear branch without activation.
        arrays["linear_w0"][0, :] = [-1, 0, -1, 0]
        arrays["linear_w1"][0, 0] = 1
        arrays["nonlinear_b6"][:] = 1
        np.savez(self.path, **arrays)
        x = np.array([[0.05, 100, 900], [0.12, 200, 950]])
        y = predict_networks(x, self.path)
        np.testing.assert_allclose(y["DNN"], [470, 470])
        np.testing.assert_allclose(y["MFNN"], [430, 420])
        scaled = predict_scaled_mfnn(x / arrays["x_scale"], self.path)
        np.testing.assert_allclose(scaled, [-7, -8])

    def test_bad_inputs_and_checkpoint(self):
        for bad in ([[0.1, 100]], [[np.nan, 100, 300]], [0.1, 100, 300]):
            with self.assertRaises(ValueError):
                predict_networks(bad, self.path)
        np.savez(self.path, unused=np.zeros(1))
        with self.assertRaisesRegex(ValueError, "Missing checkpoint arrays"):
            predict_networks([[0.1, 100, 300]], self.path)


if __name__ == "__main__":
    unittest.main()
