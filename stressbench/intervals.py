"""Pointwise Gaussian prediction intervals for individual stress observations."""

from statistics import NormalDist

import numpy as np


NOMINAL_LEVEL = 0.99
Z = NormalDist().inv_cdf((1.0 + NOMINAL_LEVEL) / 2.0)
DIAGNOSTIC_COLUMNS = (
    "mean_width_mpa", "median_width_mpa", "p95_width_mpa", "max_width_mpa",
    "mean_interval_score_mpa", "below_lower", "above_upper", "negative_lower",
)


def interval_diagnostics(target, lower, upper):
    """Summarize full widths, missed observations and the central interval score."""
    y, lo, hi = (np.asarray(x, dtype=float) for x in (target, lower, upper))
    if y.ndim != 1 or not y.size or y.shape != lo.shape or y.shape != hi.shape:
        raise ValueError("Expected nonempty aligned vectors of observations and bounds")
    if not np.isfinite([y, lo, hi]).all() or np.any(lo > hi):
        raise ValueError("Expected finite observations and ordered interval bounds")
    with np.errstate(over="raise", invalid="raise"):
        width = hi - lo
        missed = np.maximum(lo - y, 0) + np.maximum(y - hi, 0)
        score = width + 2 * missed / (1 - NOMINAL_LEVEL)
        return (float(width.mean()), float(np.median(width)), float(np.quantile(width, .95)),
                float(width.max()), float(score.mean()), int((y < lo).sum()),
                int((y > hi).sum()), int((lo < 0).sum()))


def prediction_interval(mean, predictive_std):
    """Return the half-width and both endpoints in the same units as the mean."""
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(predictive_std, dtype=float)
    if mean.shape != std.shape or not mean.size:
        raise ValueError("Expected aligned, non-empty means and standard deviations")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std < 0).any():
        raise ValueError("Expected finite means and finite non-negative standard deviations")
    with np.errstate(over="raise", invalid="raise"):
        half = Z * std
        return half, mean - half, mean + half
