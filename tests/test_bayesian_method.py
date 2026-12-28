"""Checks of the published Gaussian likelihood and the two physical penalties."""

import math
import os
import unittest

from stressbench.__main__ import parser


class ScheduleTests(unittest.TestCase):
    def test_section_four_defaults(self):
        cli = parser()
        args = cli.parse_args(["bayes", "--input", ".", "--out", "out", "--features", "f"])
        self.assertEqual((args.epochs, args.batch_size, args.burn_in, args.frequency),
                         (25000, 256, 10000, 50))
        args = cli.parse_args(["train", "--input", ".", "--out", "out"])
        self.assertEqual((args.epochs, args.batch_size, args.rho), (25000, 256, 1e-4))


@unittest.skipUnless(os.getenv("STRESSBENCH_TEST_TRAIN") == "1", "optional torch")
class MethodTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("STRESSBENCH_TEST_CUDA") == "1", "optional CUDA")
    def test_captured_map_updates_match_direct_updates(self):
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from unittest.mock import patch
        from stressbench.bayesian import fit_posterior, build_model

        class Evidence:
            def log_marginal_likelihood(self, precision):
                return -precision.sum()

        weights = []
        for captured in (False, True):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(7)
                x = torch.rand(23, 4).cuda()
                data = TensorDataset(x, x[:, 2:3])
                loader = DataLoader(data, batch_size=8, shuffle=True)
                model = build_model(width=6, depth=2).cuda()
                with patch("stressbench.bayesian._posterior", return_value=Evidence()):
                    fit_posterior(model, loader, low_feature=lambda v: v[:, 1:2],
                                  center=(0., 5., 0., 7.), scale=(1., 1., 1., 1.),
                                  epochs=3, burn_in=1, frequency=1, hypersteps=2,
                                  cuda_graphs=captured, cached_evidence=False)
                weights.append(torch.nn.utils.parameters_to_vector(model.parameters()).detach())
        torch.testing.assert_close(*weights, rtol=2e-5, atol=2e-6)

    def test_equations_18_to_21_and_32(self):
        import torch
        from stressbench.bayesian import NaturalGaussian, gaussian_nll

        logits = torch.tensor([[2., -1.], [-3., 0.], [0., 4.]], dtype=torch.float64,
                              requires_grad=True)
        eta = NaturalGaussian()(logits)
        a, b = eta.unbind(1)
        torch.testing.assert_close(b, -torch.log1p(logits[:, 1].exp()))
        y = torch.tensor([-2., 0., 3.], dtype=torch.float64)
        actual = gaussian_nll(y, eta)
        printed = -(a*y + b*y.square() + a.square() / (4*b)
                    + 0.5 * (-2*b).log() - 0.5 * math.log(2*math.pi)).mean()
        dist = torch.distributions.Normal(-a / (2*b), (-2*b).rsqrt())
        torch.testing.assert_close(actual, printed)
        torch.testing.assert_close(actual, -dist.log_prob(y).mean())
        g1, = torch.autograd.grad(actual, logits, retain_graph=True)
        g2, = torch.autograd.grad(printed, logits)
        torch.testing.assert_close(g1, g2)

    def test_physics_in_physical_units_with_low_feature_path(self):
        import torch
        from stressbench.bayesian import _augment, physics_losses, objective, gaussian_nll

        x = torch.tensor([[0., -1., 0.], [0., 1., 0.]], requires_grad=True)
        center, scale = (0., 5., 0., 10.), (1., 2., 1., 4.)
        # Total standardized rate derivative is 1 - 3, strain derivative is positive.
        fused = _augment(x, lambda v: -3 * v[:, 1:2])
        mu = fused[:, 0] + fused[:, 1] + fused[:, 3]
        eta = torch.stack((mu, torch.full_like(mu, -0.5)), dim=1)
        hard, ent = physics_losses(x, eta, center, scale)
        self.assertAlmostEqual(hard.item(), 4.0)
        self.assertAlmostEqual(ent.item(), 0.0)
        # Physical stresses are 18 and 2 MPa, and both rates are positive.
        y = torch.zeros(2)
        loss = objective(x, y, eta, center, scale)
        torch.testing.assert_close(loss, gaussian_nll(y, eta) + 20)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_dissipation_and_rate_hardening_are_distinct(self):
        import torch
        from stressbench.bayesian import physics_losses

        x = torch.tensor([[0., 0., 0.]], requires_grad=True)
        mu = -x[:, 0] + x[:, 1] - 2
        eta = torch.stack((mu, torch.full_like(mu, -0.5)), dim=1)
        hard, ent = physics_losses(x, eta, (0., 7., 0., 6.), (1., 2., 1., 4.))
        self.assertEqual(hard.item(), 0)
        self.assertEqual(ent.item(), 14)

    def test_objective_is_invariant_to_physical_unit_changes(self):
        import torch
        from stressbench.bayesian import objective

        x = torch.tensor([[0., 0., 0.], [0., 1., 0.]], requires_grad=True)
        mu = -x[:, 1] - 2
        eta = torch.stack((mu, torch.full_like(mu, -0.5)), dim=1)
        a = objective(x, mu, eta, (0., 7., 0., 6.), (1., 2., 1., 4.))
        b = objective(x, mu, eta, (0., 420., 0., 6000.), (1., 120., 1., 4000.))
        torch.testing.assert_close(a, b)

    def test_posterior_total_variance_preserves_fitted_parameters(self):
        import torch
        from stressbench.bayesian import predictive_moments

        # At eta=(3,-0.5), the mean gradient with respect to eta is (1,6).
        model = torch.nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[3.], [-0.5]]))
        original = model.weight.detach().clone()
        draws = torch.tensor([[2.5, -0.75], [3.5, -0.25]])
        mu, ep, al = predictive_moments(model, draws, torch.ones(3, 1))
        for values, expected in ((mu, 3.), (ep, 4.), (al, 1.)):
            torch.testing.assert_close(values, torch.full_like(values, expected))
        torch.testing.assert_close(original, model.weight)
