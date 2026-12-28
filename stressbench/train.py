"""Fit the DNN and MFNN baselines and export their NumPy inference weights."""

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .networks import WIDTHS, _load_weights, _low_coordinates


def _prepare(data, name, device):
    """Fit a separate population standardization for each fidelity."""
    values = np.array(data, dtype=np.float32, copy=True)
    if values.ndim != 2 or values.shape[1] != 4 or len(values) < 2:
        raise ValueError(f"{name} must contain at least two rows and four columns")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values")
    if (values[:, 1:3] <= 0).any():
        raise ValueError(f"{name} requires positive strain rates and temperatures in K")
    mean = values.mean(axis=0, dtype=np.float64)
    scale = values.std(axis=0, dtype=np.float64)
    scale[scale == 0] = 1.0
    # Keep the same float32 rounding at each step as in NumPy inference.
    values -= mean
    values /= scale
    return torch.from_numpy(values).to(device), mean, scale


def _mlp(name):
    layers = []
    widths = WIDTHS[name]
    for i, (n_in, n_out) in enumerate(zip(widths, widths[1:])):
        layer = nn.Linear(n_in, n_out)
        nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(layer.bias)
        layers.append(layer)
        if name != "linear" and i < len(widths) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class _LowFeature(nn.Module):
    """A frozen low-fidelity network with an input transform that preserves gradients."""

    def __init__(self, low, center, scale, low_center, low_scale):
        super().__init__()
        self.low = low.requires_grad_(False)
        gain, offset = _low_coordinates(center, scale, low_center, low_scale)
        self.register_buffer("gain", torch.from_numpy(gain))
        self.register_buffer("offset", torch.from_numpy(offset))

    def forward(self, x):
        return self.low(x * self.gain + self.offset)


def load_low_feature(weights_path, center, scale, device):
    """Return frozen f_L for inputs standardized by the high-fidelity training set.

    The output has shape (N, 1) in standardized low-fidelity stress units.
    Gradients flow to the input through both the change of coordinates and f_L.
    """
    arrays = _load_weights(weights_path)
    if "low_x_mean" not in arrays:
        raise ValueError("Missing low-fidelity statistics. Re-run train to create a new checkpoint.")
    center, scale = np.asarray(center, dtype=float), np.asarray(scale, dtype=float)
    if (center.shape != (4,) or scale.shape != (4,) or not np.isfinite(center).all()
            or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("Expected four finite training means and four positive scales")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        low = _mlp("low")
        for i, layer in enumerate(m for m in low if isinstance(m, nn.Linear)):
            layer.weight.copy_(torch.from_numpy(arrays[f"low_w{i}"]))
            layer.bias.copy_(torch.from_numpy(arrays[f"low_b{i}"]))
    feature = _LowFeature(low, center, scale, arrays["low_x_mean"], arrays["low_x_scale"])
    return feature.to(device=device, dtype=torch.float32).eval()


class _HighFidelity(nn.Module):
    """Combine a frozen low-fidelity feature with the three physical inputs."""

    def __init__(self, feature):
        super().__init__()
        self.feature = feature
        self.linear = _mlp("linear")
        self.nonlinear = _mlp("nonlinear")

    def forward(self, x):
        combined = torch.cat((self.feature(x), x), dim=1)
        return self.linear(combined) + self.nonlinear(combined)


def _fit(model, data, epochs, batch_size, lr, weight=1.0):
    """Return sample-weighted mean training losses, one per epoch."""
    model.train()
    params = (p for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = []
    for epoch in range(epochs):
        order = torch.randperm(len(data)).to(data.device)
        total = data.new_zeros(())
        for indices in order.split(batch_size):
            batch = data[indices]
            optimizer.zero_grad(set_to_none=True)
            loss = weight * nn.functional.mse_loss(model(batch[:, :3]), batch[:, 3:])
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(indices)
        schedule.step()
        average = total.item() / len(data)
        if not np.isfinite(average):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch + 1}")
        history.append(average)
    return history


def _fit_cuda_graphs(model, data, epochs, batch_size, lr, weight=1.0):
    """Replay one fused AdamW step per batch, including a possible shorter final batch."""
    if not data.is_cuda:
        raise ValueError("CUDA graphs require training data on a CUDA device")
    model.train()
    n = len(data)
    params = [p for p in model.parameters() if p.requires_grad]
    caller = torch.cuda.current_stream(data.device)
    stream = torch.cuda.Stream(device=data.device)
    stream.wait_stream(caller)
    with torch.cuda.device(data.device), torch.cuda.stream(stream):
        rate = data.new_tensor(lr)
        optimizer = torch.optim.AdamW(params, lr=rate, capturable=True, fused=True,
                                     weight_decay=1e-4)
        original = [p.detach().clone() for p in params]
        total = data.new_zeros(())

        def update(indices):
            batch = data[indices]
            optimizer.zero_grad(set_to_none=True)
            loss = weight * nn.functional.mse_loss(model(batch[:, :3]), batch[:, 3:])
            loss.backward()
            optimizer.step()
            total.add_(loss.detach() * len(indices))

        # A CUDA graph needs fixed shapes and addresses for all its inputs.
        sizes = sorted({min(n, batch_size), n % batch_size} - {0})
        static = {k: torch.arange(k, device=data.device) for k in sizes}
        for indices in static.values():
            for _ in range(3):
                update(indices)
        stream.synchronize()
        graphs = {}
        for size, indices in static.items():
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                update(indices)
            graphs[size] = graph

        # Undo the warmup steps in place so the captured graph keeps valid pointers.
        with torch.no_grad():
            for parameter, initial in zip(params, original):
                parameter.copy_(initial)
                for buffer in optimizer.state[parameter].values():
                    buffer.zero_()
        stream.synchronize()

        # Closed form of CosineAnnealingLR with eta_min=0, evaluated before each epoch.
        rates = data.new_tensor([lr * (1 + math.cos(math.pi * t / epochs)) / 2
                                 for t in range(epochs)])
        losses = data.new_empty(epochs)
        for epoch in range(epochs):
            order = torch.randperm(n).to(data.device, non_blocking=True)
            rate.copy_(rates[epoch])
            total.zero_()
            for indices in order.split(batch_size):
                static[len(indices)].copy_(indices)
                graphs[len(indices)].replay()
            losses[epoch].copy_(total)
        history = [value / n for value in losses.tolist()]
        steps = optimizer.state[params[0]]["step"].item()
        if steps != math.ceil(n / batch_size) * epochs:
            raise RuntimeError(f"Unexpected CUDA graph optimizer step count: {steps}")
    caller.wait_stream(stream)
    for epoch, loss in enumerate(history, start=1):
        if not math.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
    return history


def _export(path, dnn, high, mean, scale, low_mean, low_scale):
    """Store numeric inference arrays, including both sets of training statistics."""
    arrays = {
        "x_mean": mean[:3],
        "x_scale": scale[:3],
        "y_mean": mean[3:],
        "y_scale": scale[3:],
        "low_x_mean": low_mean[:3],
        "low_x_scale": low_scale[:3],
        "low_y_mean": low_mean[3:],
        "low_y_scale": low_scale[3:],
    }
    networks = {"dnn": dnn, "low": high.feature.low,
                "linear": high.linear, "nonlinear": high.nonlinear}
    for name, network in networks.items():
        layers = (m for m in network if isinstance(m, nn.Linear))
        for i, layer in enumerate(layers):
            arrays[f"{name}_w{i}"] = layer.weight.detach().cpu().numpy()
            arrays[f"{name}_b{i}"] = layer.bias.detach().cpu().numpy()
    if any(not np.isfinite(a).all() for a in arrays.values()):
        raise FloatingPointError("Cannot export non-finite network parameters")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)


def train_networks(
    low, high, weights_path, *, epochs=25000, batch_size=256, rho=1e-4, seed=42,
    device="cpu", cuda_graphs=False
):
    """Train both networks for the specified number of epochs per stage.

    Each training matrix has columns (strain, strain rate in s^-1, temperature
    in K, stress in MPa). Keep evaluation samples out of both matrices.
    The DNN and MFNN correction share the supplied high-fidelity data. The
    low branch always uses its own training statistics, including at inference.

    With a CUDA device, cuda_graphs=True captures batch updates using fused
    AdamW. Floating-point rounding can differ from ordinary execution.

    Return loss histories for dnn, low (rho times MSE), and high. The saved
    NPZ can be passed directly to predict_networks.
    """
    if not isinstance(epochs, (int, np.integer)) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 2:
        raise ValueError("batch_size must be an integer of at least two")
    if not np.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be finite and positive")
    if cuda_graphs and torch.device(device).type != "cuda":
        raise ValueError("CUDA graphs require a CUDA device")
    fit = _fit_cuda_graphs if cuda_graphs else _fit
    low_data, low_mean, low_scale = _prepare(low, "low", device)
    high_data, mean, scale = _prepare(high, "high", device)

    # Initialize networks and generate all shuffles on CPU, restoring the
    # caller's RNG state when done. This also keeps GPU RNGs untouched.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        dnn = _mlp("dnn").to(device=device, dtype=torch.float32)
        low_net = _mlp("low").to(device=device, dtype=torch.float32)
        history = {}
        history["dnn"] = fit(dnn, high_data, epochs, batch_size, 1e-3)
        history["low"] = fit(low_net, low_data, epochs, batch_size, 1e-2, rho)
        feature = _LowFeature(low_net, mean, scale, low_mean, low_scale)
        correction = _HighFidelity(feature).to(device=device, dtype=torch.float32)
        history["high"] = fit(correction, high_data, epochs, batch_size, 1e-3)
    _export(weights_path, dnn, correction, mean, scale, low_mean, low_scale)
    return history
