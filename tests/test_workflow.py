"""Run the same public commands as a user, exclusively on generated examples."""

import contextlib
import csv
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from stressbench.__main__ import main
from stressbench.data import read_cases, read_training
from stressbench.demo import generate_demo
from stressbench.networks import predict_networks


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.example = self.root / "example"
        self.inputs = self.example / "input"

    def command(self, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            main(list(map(str, args)))

    def test_demo_and_reference(self):
        self.command("demo", "--out", self.example)
        ref = self.example / "results" / "metrics_summary.csv"
        second = self.root / "second"
        self.command("evaluate", "--input", self.inputs, "--out", second, "--reference", ref)
        self.assertEqual(ref.read_text(), (second / ref.name).read_text())
        with (second / "metrics_by_case.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 49)
        with (second / "predictions.csv").open() as stream:
            points = list(csv.DictReader(stream))
        self.assertEqual(len(points), 448)
        with (second / "coverage.csv").open() as stream:
            coverage = list(csv.DictReader(stream))
        with (second / "interval_diagnostics.csv").open() as stream:
            diagnostics = {r["case_id"]: r for r in csv.DictReader(stream)}
        self.assertEqual(set(diagnostics), {r["case_id"] for r in coverage})
        for row in coverage:
            self.assertEqual(float(row["nominal_level"]), 0.99)
            group = [p for p in points if p["case_id"] == row["case_id"]]
            inside = [float(p["lower_mpa"]) <= float(p["stress_mpa"]) <= float(p["upper_mpa"])
                      for p in group]
            self.assertAlmostEqual(float(row["coverage"]), np.mean(inside))
            diagnostic = diagnostics[row["case_id"]]
            self.assertAlmostEqual(float(diagnostic["mean_width_mpa"]),
                                   2 * float(row["mean_half_width_mpa"]))
            self.assertEqual(int(diagnostic["below_lower"]) + int(diagnostic["above_upper"]),
                             len(group) - sum(inside))
            self.assertAlmostEqual(float(diagnostic["max_width_mpa"]),
                                   max(2 * float(p["half_width_mpa"]) for p in group))
            for point in group:
                half = float(point["predictive_std_mpa"]) * 2.5758293035489
                self.assertAlmostEqual(float(point["half_width_mpa"]), half)
                self.assertAlmostEqual(float(point["lower_mpa"]), float(point["MPHBNN"]) - half)
                self.assertAlmostEqual(float(point["upper_mpa"]), float(point["MPHBNN"]) + half)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.command("demo", "--out", self.example)

    def test_training_held_out(self):
        generate_demo(self.inputs)
        low = read_training(self.inputs / "low.csv")
        high = read_training(self.inputs / "high.csv")
        query = dict(read_cases(self.inputs / "query.csv", predictions=False))
        holdout = np.concatenate(list(query.values()))[:, :3]
        for samples in (low, high):
            self.assertTrue(set(map(tuple, samples[:, :3])).isdisjoint(map(tuple, holdout)))
        for key, rows in read_cases(self.inputs / "cases.csv"):
            np.testing.assert_array_equal(rows[:, :4], query[key])

    def test_graphs_require_cuda_device(self):
        error = io.StringIO()
        with contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
            self.command("train", "--input", self.inputs, "--out", self.root / "n.npz",
                         "--cuda-graphs")
        self.assertIn("requires --device cuda", error.getvalue())

    def test_limits_write_details_before_failing(self):
        self.command("demo", "--out", self.example)
        limits = self.root / "limits.csv"
        with limits.open("w", newline="") as stream:
            w = csv.writer(stream)
            w.writerow(["case_id", "mae_mpa", "rmse_mpa"])
            for k, _ in read_cases(self.inputs / "cases.csv"):
                w.writerow([k, 0., 0.])
        result = self.root / "results"
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.command("evaluate", "--input", self.inputs, "--out", result, "--limits", limits)
        with (result / "limits_check.csv").open() as stream:
            rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 7)
            self.assertTrue(all(row["passed"] == "False" for row in rows))
        self.assertFalse((result / "limits_mean.csv").exists())
        error = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(error):
            self.command("evaluate", "--input", self.inputs, "--out", result, "--limits", limits,
                         "--limit-scope", "mean")
        self.assertIn("limits_mean.csv", error.getvalue())
        with (result / "limits_mean.csv").open() as stream:
            mean, = csv.DictReader(stream)
        self.assertEqual(mean["passed"], "False")
        self.assertGreater(float(mean["delta_rmse_mpa"]), 0)

    def test_mean_limits_keep_each_case_result(self):
        self.command("demo", "--out", self.example)
        limits = self.root / "limits.csv"
        with limits.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case_id", "mae_mpa", "rmse_mpa"])
            for i, (key, _) in enumerate(read_cases(self.inputs / "cases.csv")):
                limit = 0 if i == 0 else 140
                writer.writerow([key, limit, limit])
        result = self.root / "mean"
        args = ("evaluate", "--input", self.inputs, "--limits", limits)
        self.command(*args, "--out", result, "--limit-scope", "mean")
        with (result / "limits_check.csv").open() as stream:
            details = list(csv.DictReader(stream))
        self.assertEqual(details[0]["passed"], "False")
        with (result / "limits_mean.csv").open() as stream:
            mean, = csv.DictReader(stream)
        self.assertEqual(mean["num_conditions"], "7")
        self.assertEqual(mean["passed"], "True")
        for metric in ("mae_mpa", "rmse_mpa"):
            actual = np.mean([float(row[metric]) for row in details])
            self.assertAlmostEqual(float(mean[metric]), actual)
            self.assertEqual(float(mean["max_" + metric]), 120)
            self.assertAlmostEqual(float(mean["delta_" + metric]), actual - 120)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.command(*args, "--out", self.root / "case")

    def test_mean_scope_requires_limits(self):
        error = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(error):
            self.command("evaluate", "--input", self.inputs, "--limit-scope", "mean")
        self.assertIn("--limit-scope mean requires --limits", error.getvalue())

    @unittest.skipUnless(os.getenv("STRESSBENCH_TEST_CUDA") == "1" and
                         os.getenv("STRESSBENCH_TEST_BAYES") == "1", "optional CUDA and Laplace")
    def test_captured_bayesian_training_with_tail(self):
        generate_demo(self.inputs)
        weights = self.root / "weights.npz"
        self.command("train", "--input", self.inputs, "--out", weights, "--epochs", 2,
                     "--batch-size", 70, "--device", "cuda", "--cuda-graphs")
        predictions = []
        for name, flags in (("direct", ["--no-cached-evidence", "--no-cpu-posterior"]),
                            ("captured", ["--cuda-graphs", "--no-cpu-posterior"]),
                            ("cpu_final", ["--cuda-graphs"])):
            path = self.root / (name + ".csv")
            self.command("bayes", "--input", self.inputs, "--features", weights,
                         "--out", path, "--device", "cuda", "--epochs", 3, "--burn-in", 1,
                         "--frequency", 1, "--hypersteps", 2, "--samples", 8, "--batch-size", 70,
                         *flags)
            predictions.append(np.concatenate([a[:, 4:] for _, a in read_cases(path)]))
        # Fused Adam and KFAC eigendecomposition are sensitive to rounding.
        self.assertTrue(np.isfinite(predictions).all())
        for values in predictions:
            self.assertTrue((values[:, 1:] >= 0).all())

    @unittest.skipUnless(os.getenv("STRESSBENCH_TEST_TRAIN") == "1", "optional torch")
    def test_analytic_inference_does_not_use_targets_or_draws(self):
        import torch
        from stressbench.bayesian import build_model, predict_cases

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(15)
            model = build_model(3, 1).eval()

        class UnitKFAC:
            def functional_variance(self, jac):
                return jac @ jac.transpose(1, 2)

        lap = UnitKFAC()
        points = np.array([[0.12, 30., 450., 1.], [0.16, 30., 450., 2.]])
        def predict(batch):
            rows = predict_cases(model, lap, lambda x: x[:, :1], np.zeros(4),
                                 np.ones(4), [("case", points)], batch_size=batch)
            return np.asarray([row[5:] for row in rows])
        before = predict(1)
        points[:, 3] += 200
        after = predict(2)
        np.testing.assert_allclose(before, after, rtol=1e-4)
        np.testing.assert_allclose(before[:, 1], np.hypot(before[:, 2], before[:, 3]), rtol=1e-6)

    @unittest.skipUnless(os.getenv("STRESSBENCH_TEST_TRAIN") == "1", "optional torch")
    def test_posterior_variances_and_physical_units(self):
        import torch
        from stressbench.bayesian import export_predictions

        generate_demo(self.inputs)
        training = self.inputs / "high.csv"
        y = read_training(training)[:, 3].astype(np.float32).astype(float)
        path = self.root / "predicted.csv"

        def moments(model, draws, block):
            return tuple(torch.full((len(block), 1), v) for v in (2., 9., 16.))

        with patch("stressbench.bayesian.fit_posterior") as fit:
            with patch("stressbench.bayesian.predictive_moments", side_effect=moments):
                export_predictions(training, self.inputs / "query.csv",
                                   self.inputs / "networks.npz", path, batch_size=21,
                                   cpu_posterior=False)
            fit.return_value.sample.assert_called_once_with(128)
        for _, rows in read_cases(path):
            np.testing.assert_allclose(rows[:, 4], y.mean() + 2 * y.std(), rtol=1e-6)
            np.testing.assert_allclose(rows[:, 5], 5 * y.std(), rtol=1e-6)
            np.testing.assert_allclose(rows[:, 6], 3 * y.std(), rtol=1e-6)
            np.testing.assert_allclose(rows[:, 7], 4 * y.std(), rtol=1e-6)

    @unittest.skipUnless(os.getenv("STRESSBENCH_TEST_TRAIN") == "1", "optional torch")
    def test_baseline_training_and_inference(self):
        generate_demo(self.inputs)
        weights = self.root / "fit.npz"
        self.command("train", "--input", self.inputs, "--out", weights,
                     "--epochs", 2, "--batch-size", 191)
        x = read_training(self.inputs / "high.csv")[:10, :3]
        predictions = predict_networks(x, weights)
        for result in predictions.values():
            self.assertEqual(result.shape, (10,))
            self.assertTrue(np.isfinite(result).all())
        self.command("evaluate", "--input", self.inputs, "--networks", weights,
                     "--out", self.root / "refit")

    @unittest.skipUnless(os.getenv("STRESSBENCH_TEST_BAYES") == "1", "optional Laplace fork")
    def test_cached_evidence_schedule(self):
        generate_demo(self.inputs)
        features = self.root / "features.npz"
        cases = self.root / "cached.csv"
        self.command("train", "--input", self.inputs, "--out", features, "--epochs", 2)
        args = ("bayes", "--input", self.inputs, "--features", features, "--out", cases,
                "--epochs", 3, "--burn-in", 1, "--frequency", 1, "--hypersteps", 2,
                "--prior-precision", 1e-6, "--cached-evidence", "--inference", "kfac")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.command(*args, "--evidence-lr-min", 0.1)
        self.command(*args, "--evidence-lr", 0.1, "--evidence-lr-min", 0.1)
        self.assertEqual(set(dict(read_cases(cases))),
                         set(dict(read_cases(self.inputs / "query.csv", predictions=False))))

    @unittest.skipUnless(os.getenv("STRESSBENCH_TEST_BAYES") == "1", "optional Laplace fork")
    def test_bayesian_end_to_end(self):
        generate_demo(self.inputs)
        features = self.root / "features.npz"
        cases = self.root / "posterior.csv"
        self.command("train", "--input", self.inputs, "--out", features, "--epochs", 2)
        self.command("bayes", "--input", self.inputs, "--features", features, "--out", cases,
                     "--epochs", 2, "--burn-in", 1, "--frequency", 1, "--hypersteps", 2,
                     "--samples", 8)
        query = dict(read_cases(self.inputs / "query.csv", predictions=False))
        exported = dict(read_cases(cases))
        self.assertEqual(set(query), set(exported))
        for key, rows in exported.items():
            np.testing.assert_array_equal(rows[:, :4], query[key])
            self.assertTrue(np.all(rows[:, 5] > 0))
        self.command("evaluate", "--input", self.inputs, "--cases", cases,
                     "--out", self.root / "posterior-results")
