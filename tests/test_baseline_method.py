"""Synthetic checks for the frozen low-fidelity feature and training settings."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from stressbench.networks import demo_weights, predict_scaled_mfnn


@unittest.skipUnless(os.getenv("STRESSBENCH_TEST_TRAIN") == "1", "optional torch")
class BaselineMethodTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "test.npz"

    def test_cuda_graphs_reject_cpu(self):
        from stressbench.train import train_networks

        rows = np.array([[0.03, 150, 400, 50], [0.1, 600, 680, 280]])
        with self.assertRaisesRegex(ValueError, "CUDA device"):
            train_networks(rows, rows, self.path, epochs=1, device="cpu", cuda_graphs=True)
        self.assertFalse(self.path.exists())

    def test_feature_uses_low_coordinates_and_preserves_input_gradient(self):
        import torch
        from stressbench.train import load_low_feature

        demo_weights(self.path)
        with np.load(self.path, allow_pickle=False) as checkpoint:
            arrays = dict(checkpoint)
        # Make the first coordinate pass unchanged through the positive ELU region.
        for i in range(5):
            arrays[f"low_w{i}"].fill(0)
            arrays[f"low_w{i}"][0, 0] = 1
            arrays[f"low_b{i}"].fill(0)
        arrays["low_x_mean"][0] = 0.125
        arrays["low_x_scale"][0] = 0.125
        np.savez(self.path, **arrays)
        center, scale = [0.25, 40, 490, 600], [0.25, 10, 15, 80]
        feature = load_low_feature(self.path, center, scale, "cpu")
        self.assertFalse(any(p.requires_grad for p in feature.parameters()))
        x = torch.tensor([[0., 0., 0.], [1., 0., 0.]], requires_grad=True)
        y = feature(x)
        np.testing.assert_allclose(y.detach().numpy(), [[1.], [3.]])
        gradient, = torch.autograd.grad(y.sum(), x)
        np.testing.assert_allclose(gradient.numpy(), [[2., 0., 0.], [2., 0., 0.]])

    def test_train_and_numpy_inference_agree_across_fidelities(self):
        import torch
        from stressbench import train

        low = np.array([[0.02, 100, 400, 50], [0.1, 600, 680, 280], [0.2, 900, 840, 360]])
        high = np.array([[0.1, 300, 650, 200], [0.12, 700, 780, 350], [0.14, 900, 730, 400]])
        with patch.object(train, "_fit", wraps=train._fit) as fit:
            train.train_networks(low, high, self.path, epochs=2, batch_size=2)
        self.assertEqual([call.args[4] for call in fit.call_args_list], [0.001, 0.01, 0.001])
        self.assertEqual(fit.call_args_list[1].args[5], 1e-4)
        model, rows = fit.call_args_list[2].args[:2]
        self.assertFalse(any(isinstance(m, torch.nn.BatchNorm1d) for m in model.modules()))
        x = rows[:, :3]
        expected = model.eval()(x).detach().numpy().ravel()
        np.testing.assert_allclose(predict_scaled_mfnn(x.numpy(), self.path), expected,
                                   rtol=1e-5, atol=1e-5)
        _, center, scale = train._prepare(high, "high", "cpu")
        feature = train.load_low_feature(self.path, center, scale, "cpu")
        torch.testing.assert_close(feature(x), model.feature(x))

    def test_legacy_feature_requires_a_new_fit(self):
        from stressbench.train import load_low_feature

        demo_weights(self.path)
        with np.load(self.path, allow_pickle=False) as checkpoint:
            arrays = {k: checkpoint[k] for k in checkpoint if not k.startswith(("low_x_", "low_y_"))}
        for name in ("bn_weight", "bn_var", "bn_mean", "bn_bias"):
            arrays[name] = np.ones(1, dtype=np.float32)
        np.savez(self.path, **arrays)
        with self.assertRaisesRegex(ValueError, "Re-run train"):
            load_low_feature(self.path, np.zeros(4), np.ones(4), "cpu")


@unittest.skipUnless(os.getenv("STRESSBENCH_TEST_CUDA") == "1", "optional CUDA graph replay")
class CudaGraphTests(unittest.TestCase):
    def test_graphs_match_eager_training_with_full_and_short_batches(self):
        import torch
        from stressbench import train
        from stressbench.networks import predict_networks

        if not torch.cuda.is_available():
            self.skipTest("A CUDA device is required for this test")
        rng = np.random.default_rng(17)
        # Low fidelity has two full batches. High fidelity ends in a single example.
        low = rng.uniform([0.01, 20, 300, 80], [0.4, 900, 850, 410], (8, 4))
        high = rng.uniform([0.01, 20, 300, 80], [0.4, 900, 850, 410], (5, 4))
        options = dict(epochs=3, batch_size=4, seed=7, device="cuda")
        with tempfile.TemporaryDirectory() as folder:
            eager = Path(folder) / "eager.npz"
            captured = Path(folder) / "captured.npz"
            reference = train.train_networks(low, high, eager, **options)
            with patch.object(train, "_fit_cuda_graphs", wraps=train._fit_cuda_graphs) as fit:
                actual = train.train_networks(low, high, captured, cuda_graphs=True, **options)
                self.assertEqual(fit.call_count, 3)
            for stage in ("dnn", "low", "high"):
                np.testing.assert_allclose(actual[stage], reference[stage], rtol=5e-4, atol=1e-7)
            expected = predict_networks(high[:, :3], eager)
            result = predict_networks(high[:, :3], captured)
            for key in expected:
                np.testing.assert_allclose(result[key], expected[key], rtol=5e-4, atol=0.02)
