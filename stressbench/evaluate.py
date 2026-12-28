"""Model comparison with equal weight for every experimental condition."""

import csv
from pathlib import Path

import numpy as np

from .constitutive import constitutive
from .data import load_config, read_cases, write_table
from .intervals import DIAGNOSTIC_COLUMNS, NOMINAL_LEVEL, interval_diagnostics, prediction_interval
from .networks import predict_networks

MODELS = ("MPHBNN", "MFNN", "DNN", "Poly", "JC", "JC-W", "JC-ZA")
SUMMARY = ("model", "MAE_mean", "MAE_std", "RMSE_mean", "RMSE_std", "num_conditions")
LIMIT_FIELDS = ("mae_mpa", "rmse_mpa", "max_mae_mpa", "max_rmse_mpa",
                "delta_mae_mpa", "delta_rmse_mpa", "passed")


def score(y, prediction):
    """MAE and RMSE in the same units as the target."""
    error = np.asarray(prediction, dtype=float) - y
    if np.shape(prediction) != np.shape(y) or not error.size or not np.isfinite(error).all():
        raise ValueError("Expected aligned, finite targets and predictions")
    return float(np.mean(np.abs(error))), float(np.sqrt(np.mean(error**2)))


def compare(folder, *, cases_path=None, weights_path=None):
    folder = Path(folder)
    material, moduli = load_config(folder / "parameters.json")
    inputs = dict(read_cases(cases_path or folder / "cases.csv"))
    if inputs.keys() != moduli.keys():
        raise ValueError(f"Unmatched case IDs: {sorted(inputs.keys() ^ moduli.keys())}")
    cases = []
    for key, a in inputs.items():
        x, y = a[:, :3], a[:, 3]
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            predictions = {"MPHBNN": a[:, 4]}
            predictions.update(predict_networks(x, weights_path or folder / "networks.npz"))
            predictions.update(constitutive(x, moduli[key], material))
            width, lower, upper = prediction_interval(predictions["MPHBNN"], a[:, 5])
        cases.append(dict(id=key, x=x[:, 0], rate=x[0, 1], temp=x[0, 2],
                          y=y, predictions=predictions, predictive_std=a[:, 5],
                          half_width=width, lower=lower, upper=upper))
        if a.shape[1] == 8:
            _, ep_low, ep_high = prediction_interval(predictions["MPHBNN"], a[:, 6])
            cases[-1].update(epistemic_lower=ep_low, epistemic_upper=ep_high)
    return cases


def summarize(cases):
    """Return long-form errors, interval diagnostics and macro-averaged scores."""
    errors, coverage, summary = [], [], []
    for name in MODELS:
        pairs = []
        for case in cases:
            y, pred = case["y"], case["predictions"][name]
            mae, rmse = score(y, pred)
            pairs.append((mae, rmse))
            errors.append((case["id"], name, len(y), mae, rmse))
            if name == "MPHBNN":
                w = case["half_width"]
                covered = np.mean((y >= case["lower"]) & (y <= case["upper"]))
                coverage.append((case["id"], len(y), covered, float(np.mean(w))))
        mae, rmse = np.asarray(pairs).T
        summary.append((name, mae.mean(), mae.std(), rmse.mean(), rmse.std(), len(cases)))
    return errors, coverage, sorted(summary, key=lambda row: row[1])


def verify(summary, reference, atol=1e-3):
    """Compare every aggregate against an independent reference, keyed by model."""
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and non-negative")
    if len(summary) != len(MODELS) or {r[0] for r in summary} != set(MODELS):
        raise ValueError("Summary must contain exactly one row per model")
    with Path(reference).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != SUMMARY:
            raise ValueError("Unexpected reference schema")
        rows = list(reader)
    lookup = {row["model"]: row for row in rows}
    if len(rows) != len(MODELS) or set(lookup) != set(MODELS):
        raise ValueError("Reference must contain exactly one row per model")
    worst = 0.0
    for name, *values, n in summary:
        row = lookup[name]
        if int(row["num_conditions"]) != n:
            raise ValueError(f"Condition count mismatch for {name}")
        for field, value in zip(SUMMARY[1:-1], values):
            difference = abs(float(row[field]) - value)
            if not np.isfinite(difference) or difference > atol:
                raise ValueError(f"{name} {field} differs from reference by {difference} MPa")
            worst = max(worst, difference)
    return worst


def check_limits(errors, path):
    """Check both MPHBNN errors against independent, per-condition limits in MPa."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["case_id", "mae_mpa", "rmse_mpa"]:
            raise ValueError("Expected limits columns case_id,mae_mpa,rmse_mpa")
        limits = {}
        for key, mae, rmse in reader:
            values = np.array([float(mae), float(rmse)])
            if key in limits or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"Invalid or duplicate limits for {key}")
            limits[key] = values
    measured = {k: (mae, rmse) for k, model, _, mae, rmse in errors if model == "MPHBNN"}
    if not measured or measured.keys() != limits.keys():
        raise ValueError("Limits must cover each MPHBNN condition exactly once")
    report = []
    for key, values in measured.items():
        delta = np.asarray(values) - limits[key]
        if not np.isfinite(delta).all():
            raise ValueError(f"Nonfinite error for {key}")
        report.append((key, *values, *limits[key], *delta, bool((delta <= 0).all())))
    return report


def check_mean_limits(checks):
    """Compare the mean case MAE and mean case RMSE to their respective mean limits."""
    if not checks:
        raise ValueError("Expected at least one condition for the mean limit check")
    means = np.mean([row[1:5] for row in checks], axis=0)
    if not np.isfinite(means).all():
        raise ValueError("Nonfinite mean error or limit")
    delta = means[:2] - means[2:]
    return (len(checks), *means, *delta, bool((delta <= 0).all()))


def evaluate(folder, output, *, reference=None, plots=False, cases_path=None, weights_path=None,
             limits=None, limit_scope="case"):
    if limit_scope not in ("case", "mean"):
        raise ValueError("Expected limit_scope to be 'case' or 'mean'")
    if limit_scope == "mean" and limits is None:
        raise ValueError("--limit-scope mean requires --limits")
    cases = compare(folder, cases_path=cases_path, weights_path=weights_path)
    errors, coverage, summary = summarize(cases)
    checks = check_limits(errors, limits) if limits is not None else []
    if reference is not None:
        worst = verify(summary, reference)
        print(f"Reference matched. Maximum absolute difference = {worst:.3g} MPa")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "metrics_summary.csv", SUMMARY, summary)
    write_table(output / "metrics_by_case.csv",
                ("case_id", "model", "n", "mae_mpa", "rmse_mpa"), errors)
    write_table(output / "coverage.csv",
                ("case_id", "n", "coverage", "mean_half_width_mpa", "nominal_level"),
                ((*row, NOMINAL_LEVEL) for row in coverage))
    diagnostics = [(c["id"], *interval_diagnostics(c["y"], c["lower"], c["upper"]))
                   for c in cases]
    write_table(output / "interval_diagnostics.csv", ("case_id", *DIAGNOSTIC_COLUMNS), diagnostics)
    print(f"Mean full width across cases = {np.mean([r[1] for r in diagnostics]):.4f} MPa")
    print(f"Mean interval score across cases = {np.mean([r[5] for r in diagnostics]):.4f} MPa")
    for row in diagnostics:
        if row[-1]:
            print(f"Check {row[0]} for {row[-1]} negative lower bounds.")
    write_table(output / "predictions.csv",
                ("case_id", "strain", "stress_mpa", "predictive_std_mpa",
                 "half_width_mpa", "lower_mpa", "upper_mpa", *MODELS),
                ((c["id"], *row) for c in cases for row in zip(
                    c["x"], c["y"], c["predictive_std"], c["half_width"],
                    c["lower"], c["upper"], *(c["predictions"][m] for m in MODELS)
                )))
    if plots:
        from .figures import make_figures
        make_figures(cases, output, coverage)
    if checks:
        write_table(output / "limits_check.csv", ("case_id", *LIMIT_FIELDS), checks)
        if limit_scope == "mean":
            mean = check_mean_limits(checks)
            write_table(output / "limits_mean.csv", ("num_conditions", *LIMIT_FIELDS), [mean])
            if not mean[-1]:
                raise ValueError("MPHBNN mean error limits exceeded. See limits_mean.csv")
            print("MPHBNN passed both mean error limits with equal weight per condition.")
        else:
            failed = [row[0] for row in checks if not row[-1]]
            if failed:
                raise ValueError(f"MPHBNN error limits exceeded in {', '.join(failed)}. See limits_check.csv")
            print("MPHBNN passed both error limits in every condition.")
    print(f"{len(cases)} cases, {sum(len(c['x']) for c in cases)} points")
    print(f"Nominal pointwise level = {NOMINAL_LEVEL:.2%}")
    print(f"Mean empirical coverage across cases = {np.mean([r[2] for r in coverage]):.4%}")
    print("Model      MAE (MPa)   RMSE (MPa)")
    for model, mae, _, rmse, _, _ in summary:
        print(f"{model:<9} {mae:10.4f}   {rmse:10.4f}")
    return summary
