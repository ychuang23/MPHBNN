"""Heteroscedastic high-fidelity head conditioned on the frozen low-fidelity network."""

import copy
import json
import math
from pathlib import Path
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from . import BAYES_SEED, EVIDENCE_LR, FAN_IN_DIVISOR, __version__
from .data import COLUMNS, COMPONENTS, read_cases, read_training, write_table
from .intervals import NOMINAL_LEVEL
from .posterior import analytic_moments
from .train import _prepare, load_low_feature


ETA_FLOOR = 1e-6


class NaturalGaussian(nn.Module):
    """Convert logits to Gaussian natural parameters with positive precision."""

    def forward(self, logits):
        eta2 = -F.softplus(logits[:, 1]).clamp_min(ETA_FLOOR)
        return torch.stack((logits[:, 0], eta2), dim=1)


def build_model(width=32, depth=6):
    layers = []
    for i in range(depth):
        layers.extend((nn.Linear(width if i else 4, width), nn.ELU()))
    model = nn.Sequential(*layers, nn.Linear(width, 2), NaturalGaussian())
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
    return model


def gaussian_nll(target, eta):
    """Equation (32) in completed-square form, on standardized targets."""
    precision = -2.0 * eta[:, 1]
    mean = eta[:, 0] / precision
    residual = target.reshape(-1) - mean
    nll = 0.5 * (math.log(2 * math.pi) - precision.log() + precision * residual.square())
    return nll.mean()


def physics_losses(x, eta, center, scale):
    """Equations (12) and (13) for scalar equivalent stress and plastic rate.

    x contains three standardized inputs. The derivative includes the path
    through f_L, whose weights are frozen but whose input is differentiable.
    """
    mean = eta[:, 0] / (-2.0 * eta[:, 1])
    stress = mean * scale[3] + center[3]
    rate = x[:, 1] * scale[1] + center[1]
    grad, = torch.autograd.grad(stress.sum(), x, create_graph=True)
    # Eq. (12) differentiates with respect to plastic strain RATE at fixed strain and T.
    hardening = F.relu(-grad[:, 1] / scale[1]).mean()
    dissipation = F.relu(-stress * rate).mean()
    return hardening, dissipation


def objective(x, target, eta, center, scale, penalties=(10.0, 10.0)):
    """Dimensionless form of Eq. (33). The MAP update adds the prior.

    Use the training stress and rate scales as units. Centering the factors
    of the plastic power would change its sign near the sample means.
    """
    hardening, dissipation = physics_losses(x, eta, center, scale)
    hardening = hardening / (scale[3] / scale[1])
    dissipation = dissipation / (scale[3] * scale[1])
    return (gaussian_nll(target, eta) + penalties[0] * hardening
            + penalties[1] * dissipation)


def _augment(x, low_feature):
    return torch.cat((x, low_feature(x)), dim=1)


def _posterior(model, precision, loader):
    # Heteroscedastic support lives in the research fork documented in docs/training.md.
    from laplace import KronLaplace
    from laplace.curvature.asdl import AsdlGGN

    model.eval()
    lap = KronLaplace(model, "heteroscedastic_regression",
                      prior_precision=precision, backend=AsdlGGN,
                      backend_kwargs={"differentiable": False, "kron_jac": True})
    lap.fit(loader)
    return lap


def _graph_epoch(model, loader, loss_fn, epochs, initial_precision):
    """Capture the MAP step for each batch shape. Evidence updates stay outside capture."""
    features, targets = loader.dataset.tensors
    if not features.is_cuda or loader.drop_last or loader.num_workers:
        raise ValueError("Use a CUDA TensorDataset with no dropped rows or worker processes")
    if not isinstance(loader.sampler, torch.utils.data.RandomSampler) or loader.sampler.replacement:
        raise ValueError("Graph mode expects shuffled data without replacement")
    device = features.device
    params = list(model.parameters())
    steps = epochs * len(loader)
    current = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        rate = features.new_tensor(1e-3)
        rates = torch.arange(steps, dtype=torch.float64) * (math.pi / steps)
        schedule = (1e-5 + (1e-3 - 1e-5) * (1 + rates.cos()) / 2).to(device, features.dtype)
        opt = torch.optim.Adam(params, lr=rate, capturable=True, fused=True)
        saved = copy.deepcopy(model.state_dict())
        offset = torch.zeros((), device=device, dtype=torch.long)
        precision = initial_precision.clone()
        finite = torch.ones((), device=device, dtype=torch.bool)
        sizes = {len(block) for block in features.split(loader.batch_size)}
        slots = {size: torch.arange(size, device=device) for size in sizes}

        def step(idx):
            rate.copy_(schedule.gather(0, offset.view(1)).squeeze())
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(features[idx], targets[idx], precision)
            finite.logical_and_(torch.isfinite(loss.detach()))
            loss.backward()
            opt.step()
            offset.add_(1)

        for idx in slots.values():
            for _ in range(3):
                offset.zero_()
                step(idx)
        stream.synchronize()
        graphs = {}
        for size, idx in slots.items():
            offset.zero_()
            graphs[size] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[size], stream=stream):
                step(idx)
        # Warm-up initializes all optimizer buffers. Reset them in place so
        # replay still references the captured addresses.
        model.load_state_dict(saved)
        for param in params:
            for value in opt.state[param].values():
                value.zero_()
        offset.zero_()
        finite.fill_(True)
    current.wait_stream(stream)

    def replay(epoch, fixed):
        # Preserve the generator sequence of a single-process DataLoader.
        torch.empty((), dtype=torch.int64).random_(generator=loader.generator)
        order = torch.tensor(list(loader.sampler), dtype=torch.int64).to(device, non_blocking=True)
        precision.copy_(fixed)
        for idx in order.split(loader.batch_size):
            slots[len(idx)].copy_(idx)
            graphs[len(idx)].replay()
        if epoch % 50 == 0 or epoch == epochs:
            if not finite.item() or offset.item() != epoch * len(loader):
                raise FloatingPointError(f"Invalid captured training update by epoch {epoch}")
    # Capture references raw addresses. Keep the buffers alive for all replays.
    replay.resources = opt, schedule, rate, features, targets, loss_fn
    return replay


def _cached_evidence(posterior, params):
    """Log evidence as a function of log precision with one fixed KFAC fit."""
    factors = posterior.posterior_precision
    if factors.damping or torch.as_tensor(posterior.prior_mean).abs().max().item() != 0:
        raise ValueError("Cached evidence requires undamped KFAC and a zero-mean prior")
    blocks = []
    for values in factors.eigenvalues:
        if len(values) not in (1, 2):
            raise ValueError("Unsupported Kronecker factor layout")
        blocks.append(values[0] if len(values) == 1 else torch.outer(*values).reshape(-1))
    sizes = [w.numel() for w in params]
    if [x.numel() for x in blocks] != sizes:
        raise ValueError("KFAC blocks do not match model parameters")
    spectrum = torch.cat(blocks).detach().double().cpu()
    if not torch.isfinite(spectrum).all() or (spectrum < 0).any():
        raise FloatingPointError("Expected finite non-negative curvature eigenvalues")
    group = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
    norms = torch.stack([w.detach().square().sum() for w in params]).double().cpu()
    fixed = posterior.log_likelihood.detach().double().cpu()

    def evidence(log_precision):
        prec = log_precision.double().cpu().exp()
        logdet = torch.log1p(spectrum / prec[group]).sum()
        return fixed - 0.5 * (logdet + prec.dot(norms))

    return evidence


def initial_precisions(model, prior_precision=None, prior_fan_in_divisor=None):
    """Return one initial precision per parameter tensor, in parameter order.

    The weight and bias of a linear layer start with the same precision.
    The evidence optimizer can subsequently move them independently.
    """
    if prior_precision is not None and prior_fan_in_divisor is not None:
        raise ValueError("Use either a common precision or a fan-in divisor")
    if prior_precision is not None:
        if not math.isfinite(prior_precision) or prior_precision <= 0:
            raise ValueError("Initial prior precision must be finite and positive")
        values = [float(prior_precision) for _ in model.parameters()]
    else:
        divisor = FAN_IN_DIVISOR if prior_fan_in_divisor is None else prior_fan_in_divisor
        if not math.isfinite(divisor) or divisor <= 0:
            raise ValueError("Prior fan-in divisor must be finite and positive")
        by_parameter = {
            id(p): layer.in_features / divisor
            for layer in model.modules() if isinstance(layer, nn.Linear)
            for p in layer.parameters(recurse=False)
        }
        try:
            values = [by_parameter[id(p)] for p in model.parameters()]
        except KeyError as exc:
            raise ValueError("Layerwise precision requires linear layers with no other parameters") from exc
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("Expected finite positive initial precisions")
    return values


def fit_posterior(model, loader, *, low_feature, center, scale,
                  epochs, burn_in, frequency, hypersteps, penalties=(10.0, 10.0),
                  cuda_graphs=False, prior_precision=None, prior_fan_in_divisor=None,
                  cached_evidence=True, evidence_lr=EVIDENCE_LR, evidence_lr_min=EVIDENCE_LR,
                  selection=None):
    """Optimize separate prior precisions per parameter tensor and refit the best epoch."""
    if min(epochs, frequency, hypersteps) < 1 or not 0 <= burn_in < epochs:
        raise ValueError("Use positive schedule settings and 0 <= burn_in < epochs")
    if len(penalties) != 2 or any(p < 0 or not math.isfinite(p) for p in penalties):
        raise ValueError("Expected two non-negative physical loss weights")
    if not 0 < evidence_lr_min <= evidence_lr or not math.isfinite(evidence_lr):
        raise ValueError("Use finite rates with 0 < evidence_lr_min <= evidence_lr")
    n = len(loader.dataset)
    params = list(model.parameters())
    initial = initial_precisions(model, prior_precision, prior_fan_in_divisor)
    prior_device = torch.device("cpu") if cached_evidence else params[0].device
    log_prior = nn.Parameter(params[0].new_tensor(initial, device=prior_device).log())
    if not torch.isfinite(log_prior).all():
        raise ValueError("Initial precision is outside the model's numeric range")
    prior_opt = torch.optim.Adam([log_prior], lr=evidence_lr)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR

    def map_loss(features, y, fixed):
        x = features[:, :3].detach().requires_grad_(True)
        norms = torch.stack([w.square().sum() for w in params])
        eta = model(_augment(x, low_feature))
        return objective(x, y, eta, center, scale, penalties) + fixed.dot(norms) / (2 * n)

    if cuda_graphs:
        replay = _graph_epoch(model, loader, map_loss, epochs, log_prior.detach().exp().to(params[0]))
    else:
        weight_opt = torch.optim.Adam(params, lr=1e-3)
        step_lr = anneal(weight_opt, epochs * len(loader), eta_min=1e-5)
    updates = {burn_in + 1, *range(burn_in + frequency, epochs + 1, frequency)}
    prior_lr = anneal(prior_opt, len(updates) * hypersteps, eta_min=evidence_lr_min)
    best = math.inf
    fixed = log_prior.detach().exp().to(params[0])
    for epoch in range(1, epochs + 1):
        model.train()
        if cuda_graphs:
            replay(epoch, fixed)
        else:
            for features, y in loader:
                weight_opt.zero_grad(set_to_none=True)
                loss = map_loss(features, y, fixed)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite training objective at epoch {epoch}")
                loss.backward()
                weight_opt.step()
                step_lr.step()

        if epoch not in updates:
            continue
        lap = _posterior(model, fixed, loader)
        if cached_evidence:
            evidence = _cached_evidence(lap, params)
        else:
            def evidence(log_precision):
                return lap.log_marginal_likelihood(log_precision.exp())
        for _ in range(hypersteps):
            prior_opt.zero_grad(set_to_none=True)
            evidence_loss = -evidence(log_prior) / n
            if not torch.isfinite(evidence_loss):
                raise FloatingPointError(f"Nonfinite evidence at epoch {epoch}")
            evidence_loss.backward()
            prior_opt.step()
            prior_lr.step()
        fixed = log_prior.detach().exp().to(params[0])
        loss_after_update = -evidence(log_prior) / n
        grad, = torch.autograd.grad(loss_after_update, log_prior)
        value = loss_after_update.item()
        grad_max = grad.abs().max().item()
        if not math.isfinite(value) or not math.isfinite(grad_max):
            raise FloatingPointError(f"Nonfinite evidence or gradient at epoch {epoch}")
        if value < best:
            best = value
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_precision = fixed.clone()
        print(f"Epoch {epoch}: negative log evidence / sample = {value:.6g}, "
              f"max absolute log-precision gradient = {grad_max:.6g}")
    model.load_state_dict(best_state)
    if selection is not None:
        selection.update(selected_epoch=best_epoch, best_objective=best,
                         initial_precisions=initial, penalties=list(penalties))
    return _posterior(model, best_precision, loader)


@torch.no_grad()
def predictive_moments(model, draws, inputs):
    """Propagate posterior samples through the local mean at MAP (Sec. 2.4.1).

    The expected conditional variance is evaluated at MAP, the expectation of
    its first-order Taylor expansion under the centered Gaussian perturbation.
    """
    params = {k: p.detach() for k, p in model.named_parameters()}
    mode = nn.utils.parameters_to_vector(params.values())
    if draws.ndim != 2 or draws.shape[0] < 2 or draws.shape[1] != mode.numel():
        raise ValueError("Expected at least two posterior parameter vectors")

    def conditional_mean(weights, row):
        eta = torch.func.functional_call(model, weights, (row[None, :],), strict=True)[0]
        return eta[0] / (-2 * eta[1])

    eta = model(inputs)
    noise = (-2 * eta[:, 1]).reciprocal()
    if not torch.isfinite(noise).all() or (noise <= 0).any():
        raise FloatingPointError("Invalid conditional variance at the fitted mode")
    if (eta[:, 1] >= -ETA_FLOOR).any():
        warnings.warn("Conditional precision reached the floor. Check the fit.", RuntimeWarning)
    # Differentiate the ratio so that both natural parameters contribute.
    gradients = torch.vmap(torch.func.grad(conditional_mean), in_dims=(None, 0))(params, inputs)
    jacobian = torch.cat([gradients[k].flatten(1) for k in params], dim=1)
    means = eta[:, 0] * noise + (draws - mode) @ jacobian.T
    if not torch.isfinite(means).all():
        raise FloatingPointError("Nonfinite linearized posterior means")
    return means.mean(0), means.var(0, correction=0), noise


def rebuild_cpu_posterior(model, low_feature, training, precision, batch_size=256):
    """Recompute KFAC on the selected weights in the original training row order."""
    cpu_model = copy.deepcopy(model).cpu().eval()
    feature = copy.deepcopy(low_feature).cpu().eval()
    data = training.detach().cpu()
    augmented = _augment(data[:, :3], feature).detach()
    loader = DataLoader(TensorDataset(augmented, data[:, 3:]), batch_size=batch_size, shuffle=False)
    posterior = _posterior(cpu_model, precision.detach().cpu(), loader)
    return cpu_model, feature, posterior


def export_predictions(train_path, query_path, features_path, output_path, *,
                       epochs=25000, burn_in=10000, frequency=50, hypersteps=50,
                       batch_size=256, seed=BAYES_SEED, device="cpu", samples=128, cuda_graphs=False,
                       inference="sampled", prior_precision=None, prior_fan_in_divisor=None,
                       cached_evidence=True, evidence_lr=EVIDENCE_LR,
                       evidence_lr_min=EVIDENCE_LR, cpu_posterior=True, run_info=None):
    """Export means and total, epistemic and aleatoric standard deviations in MPa."""
    if inference not in ("sampled", "kfac"):
        raise ValueError("Unknown posterior inference method")
    if batch_size < 1 or (inference == "sampled" and samples < 2):
        raise ValueError("Use a positive batch size and at least two posterior samples")
    output_path = Path(output_path)
    if run_info is not None:
        run_info = Path(run_info)
        if run_info.resolve() == output_path.resolve() or run_info.exists():
            raise ValueError("--run-info requires a new file distinct from --out")
        if (run_info.resolve() in output_path.resolve().parents or
                output_path.resolve() in run_info.resolve().parents):
            raise ValueError("An output file cannot also serve as a directory")
        run_info.parent.mkdir(parents=True, exist_ok=True)
    selection = {}
    training, center, scale = _prepare(read_training(train_path), "training", device)
    query = list(read_cases(query_path, predictions=False))
    cuda_devices = [] if training.device.type != "cuda" else [training.device.index]
    with torch.random.fork_rng(devices=cuda_devices):
        def reset_seed():
            torch.random.default_generator.manual_seed(seed)
            if cuda_devices:
                with torch.cuda.device(training.device):
                    torch.cuda.manual_seed(seed)

        reset_seed()
        low_feature = load_low_feature(features_path, center, scale, device)
        augmented = _augment(training[:, :3], low_feature).detach()
        dataset = TensorDataset(augmented, training[:, 3:])
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        model = build_model().to(device)
        posterior = fit_posterior(
            model, loader, low_feature=low_feature, center=center, scale=scale,
            epochs=epochs, burn_in=burn_in,
            frequency=frequency, hypersteps=hypersteps, cuda_graphs=cuda_graphs,
            prior_precision=prior_precision, prior_fan_in_divisor=prior_fan_in_divisor,
            cached_evidence=cached_evidence, selection=selection,
            evidence_lr=evidence_lr, evidence_lr_min=evidence_lr_min,
        )
        model.eval()
        if cpu_posterior:
            model, low_feature, posterior = rebuild_cpu_posterior(
                model, low_feature, training, posterior.prior_precision, batch_size)
        # Keep posterior draws independent of how many random batches were consumed.
        reset_seed()
        results = predict_cases(model, posterior, low_feature, center, scale, query,
                                batch_size=batch_size, samples=samples if inference == "sampled" else None)
    write_table(output_path, (*COLUMNS, *COMPONENTS), results)
    if run_info is not None:
        divisor = FAN_IN_DIVISOR if prior_fan_in_divisor is None else prior_fan_in_divisor
        info = dict(version=__version__, torch_version=str(torch.__version__),
                    numpy_version=np.__version__, device=str(device), cuda_graphs=cuda_graphs,
                    seed=seed, epochs=epochs, batch_size=batch_size, burn_in=burn_in,
                    frequency=frequency, hypersteps=hypersteps, prior_precision=prior_precision,
                    prior_fan_in_divisor=divisor if prior_precision is None else None,
                    evidence_lr=evidence_lr, evidence_lr_min=evidence_lr_min,
                    cached_evidence=cached_evidence, cpu_posterior=cpu_posterior,
                    inference=inference, samples=samples if inference == "sampled" else None,
                    nominal_level=NOMINAL_LEVEL,
                    objective="negative log marginal likelihood per training sample",
                    **selection)
        with run_info.open("x", encoding="utf-8") as stream:
            json.dump(info, stream, indent=2, allow_nan=False)
            stream.write("\n")


@torch.no_grad()
def predict_cases(model, posterior, low_feature, center, scale, query, *, batch_size=256, samples=None):
    """Predict held-out rows with a fitted posterior. None uses analytic moments."""
    if batch_size < 1 or (samples is not None and samples < 2):
        raise ValueError("Expected positive batch size and at least two draws if sampling")
    device = next(model.parameters()).device
    draws = posterior.sample(samples) if samples is not None else None
    results = []
    for key, rows in query:
        x = rows[:, :3].astype(np.float32)
        x -= center[:3]
        x /= scale[:3]
        inputs = _augment(torch.as_tensor(x, device=device), low_feature)
        parts = []
        for block in inputs.split(batch_size):
            if draws is None:
                moments = analytic_moments(model, posterior, block)
            else:
                moments = predictive_moments(model, draws, block)
            mu, epistemic, noise = (v.detach().reshape(-1) for v in moments)
            if any(v.numel() != len(block) for v in (mu, epistemic, noise)):
                raise ValueError(f"Misaligned posterior outputs for {key}")
            if (epistemic < 0).any() or (noise < 0).any():
                raise FloatingPointError(f"Negative variance component for {key}")
            std = (epistemic + noise).sqrt()
            parts.append(torch.stack((mu, std, epistemic.sqrt(), noise.sqrt()), dim=1))
        prediction = torch.cat(parts).cpu().numpy().astype(float) * scale[3]
        prediction[:, 0] += center[3]
        if not np.isfinite(prediction).all():
            raise FloatingPointError(f"Nonfinite prediction for {key}")
        results.extend((key, *row, *pred) for row, pred in zip(rows, prediction))
    return results
