"""Release defaults, layerwise priors and optional run metadata on synthetic data."""

import contextlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

from stressbench import __version__
from stressbench.__main__ import main, parser
from stressbench.data import read_cases
from stressbench.demo import generate_demo


class ReleaseOptions(unittest.TestCase):
    def test_command_defaults(self):
        cli = parser()
        self.assertEqual(cli.parse_args(["demo"]).seed, 42)
        self.assertEqual(cli.parse_args(["train", "--input", ".", "--out", "n"]).seed, 42)
        args = cli.parse_args(["bayes", "--input", ".", "--features", "n", "--out", "p"])
        self.assertEqual((args.seed, args.samples), (711, 128))
        self.assertEqual((args.evidence_lr, args.evidence_lr_min), (0.05, 0.05))
        self.assertTrue(args.cached_evidence and args.cpu_posterior)
        self.assertIsNone(args.prior_precision)
        self.assertIsNone(args.prior_fan_in_divisor)
        self.assertIsNone(args.run_info)

    def test_prior_options_are_exclusive(self):
        cli = parser()
        base = ["bayes", "--input", ".", "--features", "n", "--out", "p"]
        args = cli.parse_args(base + ["--prior-fan-in-divisor", "2", "--no-cached-evidence",
                                      "--no-cpu-posterior", "--run-info", "record.json"])
        self.assertEqual(args.prior_fan_in_divisor, 2)
        self.assertFalse(args.cached_evidence)
        self.assertFalse(args.cpu_posterior)
        self.assertEqual(args.run_info, Path("record.json"))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.parse_args(base + ["--prior-precision", "4", "--prior-fan-in-divisor", "2"])


@unittest.skipUnless(os.getenv("STRESSBENCH_TEST_TRAIN") == "1", "optional torch")
class PriorTests(unittest.TestCase):
    def test_precisions_follow_parameter_order_and_actual_layer_sizes(self):
        import torch
        from stressbench.bayesian import build_model, initial_precisions

        with torch.random.fork_rng(devices=[]):
            model = build_model()
            custom = torch.nn.Sequential(torch.nn.Linear(4, 6, bias=False),
                                         torch.nn.ELU(), torch.nn.Linear(6, 2))
        self.assertEqual(initial_precisions(model), [3.5] * 2 + [28.] * 12)
        self.assertEqual(initial_precisions(custom, prior_fan_in_divisor=2), [2., 3., 3.])
        self.assertEqual(initial_precisions(custom, prior_precision=4), [4.] * 3)

    def test_invalid_priors(self):
        import torch
        from stressbench.bayesian import initial_precisions

        with torch.random.fork_rng(devices=[]):
            model = torch.nn.Linear(4, 2)
        for field in ("prior_fan_in_divisor", "prior_precision"):
            for value in (0., -1., math.inf, math.nan):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    initial_precisions(model, **{field: value})
        with self.assertRaises(ValueError):
            initial_precisions(model, prior_precision=1, prior_fan_in_divisor=2)


class MetadataTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("STRESSBENCH_TEST_TRAIN") == "1", "optional torch")
    def test_run_info_does_not_replace_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output, record = root / "predictions.csv", root / "run.json"
            record.write_text("keep", encoding="utf-8")
            for path in (output, record):
                with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                    main(["bayes", "--input", tmp, "--features", "unused", "--out", str(output),
                          "--run-info", str(path)])
                self.assertIn("--run-info", err.getvalue())
            self.assertFalse(output.exists())
            self.assertEqual(record.read_text(encoding="utf-8"), "keep")

    @unittest.skipUnless(os.getenv("STRESSBENCH_TEST_BAYES") == "1", "optional Laplace fork")
    def test_run_info_matches_cpu_fit(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            inputs = Path(tmp) / "input"
            generate_demo(inputs)
            output, record = Path(tmp) / "predictions.csv", Path(tmp) / "meta" / "run.json"
            main(["bayes", "--input", str(inputs), "--features", str(inputs / "networks.npz"),
                  "--out", str(output), "--epochs", "2", "--burn-in", "1", "--hypersteps", "2",
                  "--run-info", str(record)])
            info = json.loads(record.read_text(encoding="utf-8"))
            self.assertEqual(info["version"], __version__)
            self.assertEqual((info["seed"], info["epochs"], info["selected_epoch"]), (711, 2, 2))
            self.assertTrue(math.isfinite(info["best_objective"]))
            self.assertEqual(info["initial_precisions"], [3.5] * 2 + [28.] * 12)
            self.assertEqual((info["evidence_lr"], info["evidence_lr_min"]), (0.05, 0.05))
            self.assertTrue(info["cached_evidence"] and info["cpu_posterior"])
            self.assertEqual((info["samples"], info["nominal_level"]), (128, 0.99))
            self.assertEqual(sum(len(a) for _, a in read_cases(output)), 448)
