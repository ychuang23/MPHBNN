"""Independent checks of KFAC evidence and linearized predictions."""

import os
import unittest


@unittest.skipUnless(os.getenv("STRESSBENCH_TEST_TRAIN") == "1", "optional torch")
class PosteriorTests(unittest.TestCase):
    def setUp(self):
        import torch
        from stressbench.bayesian import build_model

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            self.model = build_model(width=3, depth=1).double().eval()
            self.x = 0.3 * torch.randn(5, 4, dtype=torch.float64)
        self.params = tuple(self.model.parameters())
        self.prior = torch.arange(1, len(self.params) + 1, dtype=torch.float64)

    def test_kfac_mean_jacobian_matches_separate_parameter_gradients(self):
        import torch
        from stressbench.posterior import analytic_moments

        # Distinct row and column covariance factors for every weight or bias.
        factors = []
        for i, param in enumerate(self.params):
            rows, cols = param.reshape(param.shape[0], -1).shape
            a = torch.eye(rows, dtype=param.dtype) * (i + 1) + 0.2
            b = torch.eye(cols, dtype=param.dtype) + 0.3
            factors.append((a, b))

        class BlockKFAC:
            def functional_variance(self, jac):
                chunks = jac.split([a.size(0) * b.size(0) for a, b in factors], dim=2)
                return sum(part @ torch.kron(a, b) @ part.transpose(1, 2)
                           for part, (a, b) in zip(chunks, factors))

        posterior = BlockKFAC()
        mean, epistemic, noise = analytic_moments(self.model, posterior, self.x)
        eta = self.model(self.x)
        reference = -eta[:, 0] / (2 * eta[:, 1])
        expected = []
        for value in reference:
            grads = torch.autograd.grad(value, self.params, retain_graph=True)
            variance = value.new_zeros(())
            for grad, (a, b) in zip(grads, factors):
                g = grad.reshape(a.size(0), b.size(0))
                variance += (g * (a @ g @ b)).sum()
            expected.append(variance)
        torch.testing.assert_close(mean, reference.detach())
        torch.testing.assert_close(epistemic, torch.stack(expected), rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(noise, -0.5 / eta[:, 1].detach())
        self.assertTrue(all(p.grad is None for p in self.params))
        for single, all_rows in zip(analytic_moments(self.model, posterior, self.x[:1]),
                                    (mean, epistemic, noise)):
            self.assertEqual(single.shape, (1,))
            torch.testing.assert_close(single, all_rows[:1])

    def test_blocked_backend_receives_three_dimensional_jacobians(self):
        import torch
        from stressbench.posterior import analytic_moments

        shapes = []

        class IdentityCovariance:
            def functional_variance(self, jac):
                shapes.append(tuple(jac.shape))
                return jac @ jac.transpose(1, 2)

        data = self.x[:1].repeat(257, 1)
        _, epistemic, _ = analytic_moments(self.model, IdentityCovariance(), data)
        size = sum(p.numel() for p in self.params)
        self.assertEqual(shapes, [(256, 1, size), (1, 1, size)])
        self.assertEqual(epistemic.shape, (257,))
        torch.testing.assert_close(epistemic, epistemic[0].expand_as(epistemic))

    def test_invalid_query_or_backend_variance(self):
        from stressbench.posterior import analytic_moments

        class InvalidKFAC:
            def functional_variance(self, jac):
                return jac.new_full((len(jac), 1, 1), -1.0)

        for x in (self.x[:0], self.x[:, :3], self.x * float("nan")):
            with self.assertRaises(ValueError):
                analytic_moments(self.model, InvalidKFAC(), x)
        with self.assertRaises(FloatingPointError):
            analytic_moments(self.model, InvalidKFAC(), self.x)

    @unittest.skipUnless(os.getenv("STRESSBENCH_TEST_BAYES") == "1", "optional Laplace fork")
    def test_cached_evidence_and_gradients(self):
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from stressbench.bayesian import _cached_evidence, _posterior

        model = self.model.float()
        x = self.x.float()
        loader = DataLoader(TensorDataset(x, x[:, :1]), batch_size=3)
        lap = _posterior(model, self.prior.float(), loader)
        cached = _cached_evidence(lap, list(model.parameters()))
        for scale in (1e-6, 1., 100.):
            log_delta = (self.prior.float() * scale).log().requires_grad_()
            expected = lap.log_marginal_likelihood(log_delta.exp())
            actual = cached(log_delta)
            torch.testing.assert_close(actual.float(), expected, rtol=2e-5, atol=1e-5)
            g, = torch.autograd.grad(actual, log_delta)
            reference, = torch.autograd.grad(expected, log_delta)
            torch.testing.assert_close(g, reference, rtol=2e-5, atol=1e-5)

    @unittest.skipUnless(os.getenv("STRESSBENCH_TEST_BAYES") == "1", "optional Laplace fork")
    def test_research_kfac_mean_path(self):
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from stressbench.bayesian import _posterior
        from stressbench.posterior import analytic_moments

        model = self.model.float()
        x = self.x.float()
        loader = DataLoader(TensorDataset(x, x[:, :1]), batch_size=3)
        lap = _posterior(model, self.prior.float(), loader)
        reference = lap(x, het_approx="mean")
        actual = analytic_moments(model, lap, x)
        for value, expected in zip(actual, reference):
            torch.testing.assert_close(value, expected, rtol=1e-4, atol=1e-6)
