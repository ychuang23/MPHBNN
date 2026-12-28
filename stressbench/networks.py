"""NumPy evaluation of the single- and multi-fidelity neural baselines.

High- and low-fidelity features have independent training statistics.
All arrays in the portable checkpoint are numerical, with linear weights in
(out_features, in_features) order. The archive contains no Python objects.
"""

from pathlib import Path

import numpy as np


# Widths include the input and output of each subnetwork.
WIDTHS = {
    "dnn": (3, 32, 32, 32, 1),
    "low": (3, 64, 64, 64, 64, 1),
    "linear": (4, 5, 1),
    "nonlinear": (4, 32, 32, 32, 32, 32, 32, 1),
}
BN_EPS = 1e-5
LOW_STATS = {"low_x_mean": (3,), "low_x_scale": (3,), "low_y_mean": (1,), "low_y_scale": (1,)}
LEGACY_BN = {"bn_mean": (1,), "bn_var": (1,), "bn_weight": (1,), "bn_bias": (1,)}


def _load_weights(path):
    """Validate both array dimensions and normalization statistics."""
    shapes = {
        "x_mean": (3,), "x_scale": (3,), "y_mean": (1,), "y_scale": (1,),
    }
    for name, widths in WIDTHS.items():
        for i, (n_in, n_out) in enumerate(zip(widths, widths[1:])):
            shapes[f"{name}_w{i}"] = (n_out, n_in)
            shapes[f"{name}_b{i}"] = (n_out,)

    arrays = {}
    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.files)
        if keys & LOW_STATS.keys() and keys & LEGACY_BN.keys():
            raise ValueError("Ambiguous checkpoint: low-fidelity statistics and legacy batch normalization")
        shapes.update(LOW_STATS if keys & LOW_STATS.keys() else LEGACY_BN)
        missing = sorted(shapes.keys() - set(archive.files))
        if missing:
            raise ValueError(f"Missing checkpoint arrays: {', '.join(missing)}")
        for key, shape in shapes.items():
            a = archive[key]
            if a.shape != shape or a.dtype.kind != "f":
                raise ValueError(f"Expected a floating-point {key} of shape {shape}")
            dtype = np.float64 if key.startswith(("x_", "y_")) or key in LOW_STATS else np.float32
            a = np.asarray(a, dtype=dtype)
            if not np.isfinite(a).all():
                raise ValueError(f"Non-finite values in {key}")
            arrays[key] = a
    for key in ("x_scale", "y_scale", "low_x_scale", "low_y_scale"):
        if key in arrays and np.any(arrays[key] <= 0):
            raise ValueError(f"{key} must be strictly positive")
    if "bn_var" in arrays and np.any(arrays["bn_var"] < 0):
        raise ValueError("bn_var must be non-negative")
    return arrays


def _forward(x, weights, name):
    """Apply affine layers, using ELU only on nonlinear hidden layers."""
    n_layers = len(WIDTHS[name]) - 1
    for i in range(n_layers):
        x = x @ weights[f"{name}_w{i}"].T + weights[f"{name}_b{i}"]
        if name != "linear" and i < n_layers - 1:
            # ELU(alpha=1). Avoid evaluating an exponential on positive inputs.
            np.expm1(x, out=x, where=x < 0)
    return x


def _features(x):
    x = np.array(x, dtype=np.float32, copy=True)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite inputs of shape (N, 3)")
    return x


def _low_coordinates(center, scale, low_center, low_scale):
    """Affine map from standardized high-fidelity inputs to the low-fidelity frame."""
    gain = scale[:3] / low_scale[:3]
    offset = (center[:3] - low_center[:3]) / low_scale[:3]
    return gain.astype(np.float32), offset.astype(np.float32)


def _mfnn(x, weights):
    if "low_x_mean" in weights:
        gain, offset = _low_coordinates(weights["x_mean"], weights["x_scale"],
                                        weights["low_x_mean"], weights["low_x_scale"])
        low = _forward(x * gain + offset, weights, "low")
    else:
        # Older checkpoints used the high-fidelity inputs and batch normalization.
        low = _forward(x, weights, "low")
        low -= weights["bn_mean"]
        low /= np.sqrt(weights["bn_var"] + BN_EPS)
        low *= weights["bn_weight"]
        low += weights["bn_bias"]
    high_x = np.concatenate((low, x), axis=1)
    return _forward(high_x, weights, "linear") + _forward(high_x, weights, "nonlinear")


def predict_scaled_mfnn(x_scaled, weights_path):
    """Return standardized MFNN predictions of shape (N,) for standardized inputs.

    Callers supplying an auxiliary feature for another model must use the
    normalization expected by the corresponding checkpoint.
    """
    x = _features(x_scaled)
    y = _mfnn(x, _load_weights(weights_path))[:, 0]
    if not np.isfinite(y).all():
        raise ValueError("Non-finite predictions from MFNN")
    return y


def predict_networks(x, weights_path):
    """Predict stress in MPa for each row of a finite (N, 3) array.

    Column order is strain, strain rate in s^-1, temperature in K.
    Return a dictionary mapping DNN and MFNN to one-dimensional arrays.
    """
    x = _features(x)
    weights = _load_weights(weights_path)

    # Preserve the float32 rounding of each in-place standardization step.
    x -= weights["x_mean"]
    x /= weights["x_scale"]
    dnn = _forward(x, weights, "dnn")
    mfnn = _mfnn(x, weights)

    predictions = {}
    for name, y in (("DNN", dnn), ("MFNN", mfnn)):
        y *= weights["y_scale"]
        y += weights["y_mean"]
        if not np.isfinite(y).all():
            raise ValueError(f"Non-finite predictions from {name}")
        predictions[name] = y[:, 0]
    return predictions


def demo_weights(path, seed=42):
    """Create an untrained, synthetic checkpoint for examples and tests."""
    rng = np.random.default_rng(seed)
    # These illustrative scales are independent of experimental data.
    arrays = {
        "x_mean": np.array([0.25, 3000.0, 700.0]),
        "x_scale": np.array([0.25, 3000.0, 300.0]),
        "y_mean": np.array([1000.0]),
        "y_scale": np.array([100.0]),
        "low_x_mean": np.array([0.22, 2600.0, 680.0]),
        "low_x_scale": np.array([0.2, 2200.0, 270.0]),
        "low_y_mean": np.array([900.0]),
        "low_y_scale": np.array([95.0]),
    }
    for name, widths in WIDTHS.items():
        for i, (n_in, n_out) in enumerate(zip(widths, widths[1:])):
            scale = np.sqrt(2.0 / (n_in + n_out))
            w = rng.normal(0.0, scale, (n_out, n_in))
            arrays[f"{name}_w{i}"] = w.astype(np.float32)
            arrays[f"{name}_b{i}"] = np.zeros(n_out, dtype=np.float32)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
