"""Analytical checks for constitutive laws, case-level scoring and CSV inputs."""

import json
import math
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from stressbench.constitutive import Material, constitutive
from stressbench.data import (COLUMNS, COMPONENTS, QUERY, TRAIN, load_config, read_cases,
                              read_training, write_table)
from stressbench.evaluate import (MODELS, SUMMARY, compare, score, summarize, verify,
                                  check_limits, check_mean_limits)
from stressbench.intervals import NOMINAL_LEVEL, interval_diagnostics, prediction_interval


# Fictional coefficients chosen for hand calculations at two reference points.
MATERIAL = Material(
    a=50, b=30, n=0.5, c=0.25, m=2,
    za_a=20, za_b=40, za_n=1, za_c3=0.002, za_c4=0.001,
    poly_c3=0.5, poly_c4=1, rate_ref=2, temp_ref=300,
    temp_melt=900, modulus_ref=80000, nu=0.2, nu_ref=0.2,
)


class ConstitutiveTests(unittest.TestCase):
    def test_reference_rate_temperature_and_modulus(self):
        values = constitutive([[0.25, 2, 300]], MATERIAL.modulus_ref, MATERIAL)
        self.assertEqual(set(values), {"JC", "JC-W", "JC-ZA", "Poly"})
        for model in ("JC", "JC-W", "Poly"):
            np.testing.assert_allclose(values[model], [65])
        np.testing.assert_allclose(values["JC-ZA"], [30 * math.exp(-0.6)])

    def test_half_temperature_span_and_half_modulus(self):
        # log(rate / reference_rate) = 1, thermal coordinate = 1/2.
        values = constitutive([[0.25, 2 * math.e, 600]], 40000, MATERIAL)
        self.assertAlmostEqual(values["JC"][0], 65 * 1.25 * 0.75)
        self.assertAlmostEqual(values["JC-W"][0], 65 * 1.25 * 0.5)
        self.assertAlmostEqual(values["Poly"][0], 65 * (1 + math.tanh(1)) * 0.5)
        self.assertAlmostEqual(values["JC-ZA"][0], 30 * math.exp(-0.6))

    def test_invalid_material_or_condition(self):
        for kwargs in ({"temp_melt": 300}, {"nu": -1}, {"m": 0}, {"a": np.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replace(MATERIAL, **kwargs)
        for modulus in (0, -1, np.inf):
            with self.subTest(modulus=modulus), self.assertRaises(ValueError):
                constitutive([[0.25, 2, 300]], modulus, MATERIAL)


class SummaryTests(unittest.TestCase):
    def test_width_penalty_both_tails_and_endpoints(self):
        stats = interval_diagnostics([0, 4, -2, 7], [0, 0, -1, 2], [2, 4, 1, 5])
        np.testing.assert_allclose(stats, [2.75, 2.5, 3.85, 4, 152.75, 1, 1, 1])
        exact = interval_diagnostics([2], [2], [2])
        self.assertEqual(exact, (0, 0, 0, 0, 0, 0, 0, 0))

    def test_invalid_interval_diagnostics(self):
        for args in (([], [], []), ([1], [0], [1, 2]), ([1], [2], [0]),
                     ([np.nan], [0], [2]), ([1], [0], [np.inf]), ([[0]], [[0]], [[2]])):
            with self.assertRaises(ValueError):
                interval_diagnostics(*args)

    def test_two_sided_gaussian_prediction_interval(self):
        self.assertEqual(NOMINAL_LEVEL, 0.99)
        half, low, high = prediction_interval([8, 3], [5, 0])
        np.testing.assert_allclose(half, [12.8791465177445, 0], rtol=1e-12)
        np.testing.assert_allclose(low, [8, 3] - half)
        np.testing.assert_allclose(high, [8, 3] + half)
        self.assertAlmostEqual(math.erf(half[0] / (5 * math.sqrt(2))), NOMINAL_LEVEL)

    def test_invalid_standard_deviations(self):
        for std in ([-1], [math.inf], [math.nan], [], [1, 2]):
            with self.subTest(std=std), self.assertRaises(ValueError):
                prediction_interval([3], std)

    def test_equal_case_weight_population_std_and_inclusive_intervals(self):
        def case(key, residuals, widths):
            # Constant prediction of ten, with targets at both interval endpoints.
            return {
                "id": key, "y": 10 + np.asarray(residuals),
                "predictions": {model: np.full(len(residuals), 10.) for model in MODELS},
                "half_width": np.asarray(widths),
                "lower": 10 - np.asarray(widths), "upper": 10 + np.asarray(widths),
            }

        errors, coverage, summary = summarize([
            case("short", [0], [0]),
            case("long", [-1, 2, 3], [1, 2, 2]),
        ])
        self.assertEqual(len(errors), 2 * len(MODELS))
        self.assertEqual(coverage[0], ("short", 1, 1, 0))
        self.assertEqual(coverage[1][:2], ("long", 3))
        np.testing.assert_allclose(coverage[1][2:], [2 / 3, 5 / 3])
        # The two cases contribute equally despite different point counts.
        half_rmse = math.sqrt(14 / 3) / 2
        self.assertEqual({row[0] for row in summary}, set(MODELS))
        for row in summary:
            np.testing.assert_allclose(row[1:], [1, 1, half_rmse, half_rmse, 2])

    def test_score_rejects_misaligned_empty_and_nonfinite_inputs(self):
        for y, pred in (([1, 2], [1]), ([], []), ([1], [np.inf]), ([np.nan], [0])):
            with self.subTest(y=y, pred=pred), self.assertRaises(ValueError):
                score(np.asarray(y), np.asarray(pred))


class FileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.cases = self.folder / "cases.csv"
        self.params = self.folder / "parameters.json"
        self.reference = self.folder / "reference.csv"
        self.row = ("sample", 0.25, 2, 300, 65, 62, 5.0)
        self.config = {"material": asdict(MATERIAL), "modulus_mpa": {"sample": 40000}}
        self.summary = [(name, i, 1, 2, 3, 4) for i, name in enumerate(MODELS)]

    def test_compare_uses_case_mapping_and_predictive_std(self):
        write_table(self.cases, COLUMNS, [self.row])
        self.params.write_text(json.dumps(self.config), encoding="utf-8")
        with patch("stressbench.evaluate.predict_networks", return_value={}):
            case, = compare(self.folder)
        np.testing.assert_allclose(case["half_width"], [12.8791465177445])
        np.testing.assert_allclose(case["predictions"]["MPHBNN"], [62])
        np.testing.assert_allclose(case["predictions"]["JC-W"], [65 / math.sqrt(2)])
        self.config["modulus_mpa"] = {"different": 40000}
        self.params.write_text(json.dumps(self.config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unmatched case IDs"):
            compare(self.folder)

    def test_epistemic_band_and_total_coverage(self):
        self.params.write_text(json.dumps(self.config), encoding="utf-8")
        write_table(self.cases, (*COLUMNS, *COMPONENTS), [(*self.row, 3, 4)])
        with patch("stressbench.evaluate.predict_networks", return_value={}):
            case, = compare(self.folder)
        np.testing.assert_allclose(case["epistemic_lower"], 62 - 3 * 2.5758293035489)
        np.testing.assert_allclose(case["epistemic_upper"], 62 + 3 * 2.5758293035489)
        np.testing.assert_allclose(case["upper"], 62 + 5 * 2.5758293035489)

    def test_invalid_case_data(self):
        for header, rows in (
            ((*COLUMNS, *COMPONENTS), [(*self.row, 3, 3)]),
            ((*COLUMNS, *COMPONENTS), [(*self.row, -3, 4)]),
            ((*QUERY, "mphbnn_mpa", "half_width_mpa"), [self.row]),
            (QUERY, [self.row[:5]]),
            (COLUMNS, []),
            (COLUMNS, [self.row[:-1]]),
            (COLUMNS, [("../bad", *self.row[1:])]),
            (COLUMNS, [(*self.row[:-1], -1)]),
            (COLUMNS, [self.row, (*self.row[:2], 3, *self.row[3:])]),
            (COLUMNS, [self.row, (*self.row[:3], 301, *self.row[4:])]),
        ):
            with self.subTest(rows=rows):
                write_table(self.cases, header, rows)
                with self.assertRaises(ValueError):
                    list(read_cases(self.cases))

    def test_invalid_training_rows(self):
        for row in ((0, 0, 300, 5), (0, 2, -1, 5), (0, 2, 300, np.nan)):
            with self.subTest(row=row):
                write_table(self.cases, TRAIN, [row])
                with self.assertRaises(ValueError):
                    read_training(self.cases)

    def test_duplicate_config_key_and_invalid_moduli(self):
        self.params.write_text(json.dumps(dict(self.config, unexpected=1)), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_config(self.params)
        self.params.write_text('{"x": 1, "x": 2}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_config(self.params)
        for value in (0, -1, True, "100"):
            self.config["modulus_mpa"]["sample"] = value
            self.params.write_text(json.dumps(self.config), encoding="utf-8")
            with self.subTest(value=value), self.assertRaises(ValueError):
                load_config(self.params)

    def test_verify_matches_by_name_and_includes_exact_tolerance(self):
        rows = list(reversed(self.summary))
        rows[-1] = (rows[-1][0], 0.125, 1, 2, 3, 4)
        write_table(self.reference, SUMMARY, rows)
        self.assertEqual(verify(self.summary, self.reference, atol=0.125), 0.125)
        with self.assertRaises(ValueError):
            verify(self.summary, self.reference, atol=0.124)

    def test_verify_rejects_bad_reference(self):
        for column, value in ((0, MODELS[1]), (2, np.nan), (4, np.inf), (5, 5)):
            rows = [list(row) for row in self.summary]
            rows[0][column] = value
            write_table(self.reference, SUMMARY, rows)
            with self.subTest(column=column), self.assertRaises(ValueError):
                verify(self.summary, self.reference)
        write_table(self.reference, SUMMARY[:-1], [])
        with self.assertRaisesRegex(ValueError, "schema"):
            verify(self.summary, self.reference)

    def test_mean_limits_weight_conditions_equally_and_require_both_metrics(self):
        header = ("case_id", "mae_mpa", "rmse_mpa")
        measured = [("A", "MPHBNN", 100, 4, 6), ("B", "MPHBNN", 2, 0, 2),
                    ("A", "MFNN", 100, 80, 99)]
        write_table(self.reference, header, [("B", 3, 5), ("A", 1, 3)])
        details = check_limits(measured, self.reference)
        self.assertFalse(details[0][-1])
        self.assertEqual(check_mean_limits(details), (2, 2, 4, 2, 4, 0, 0, True))
        for mae, rmse in ((1, 6), (3, 3)):
            with self.subTest(mae=mae, rmse=rmse):
                write_table(self.reference, header, [("B", mae, rmse), ("A", mae, rmse)])
                result = check_mean_limits(check_limits(measured, self.reference))
                self.assertEqual(result, (2, 2, 4, mae, rmse, 2 - mae, 4 - rmse, False))
        with self.assertRaises(ValueError):
            check_mean_limits([])

    def test_no_regression_separates_case_and_metric(self):
        header = ("case_id", "mae_mpa", "rmse_mpa")
        measured = [("A", "MPHBNN", 12, 1, 3), ("B", "MPHBNN", 5, 0, 2)]
        write_table(self.reference, header, [("B", 2, 2), ("A", 2, 2)])
        checks = check_limits(measured, self.reference)
        self.assertFalse(checks[0][-1])
        self.assertTrue(checks[1][-1])
        for rows in ([("A", 2, 2)], [("A", 2, 2), ("B", 1, 1), ("B", 1, 1)],
                     [("A", np.nan, 2), ("B", 2, 2)]):
            write_table(self.reference, header, rows)
            with self.assertRaises(ValueError):
                check_limits(measured, self.reference)


if __name__ == "__main__":
    unittest.main()
