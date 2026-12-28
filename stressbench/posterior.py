"""Analytic linearized KFAC predictions in standardized stress units."""

import torch


def _check_inputs(inputs):
    if (inputs.ndim != 2 or inputs.shape[1] != 4 or not len(inputs)
            or not inputs.is_floating_point() or not torch.isfinite(inputs).all()):
        raise ValueError("Expected finite augmented query inputs of shape (N, 4)")


def _mean_jacobians(model, inputs):
    """Differentiate the conditional mean through both natural parameters at the mode."""
    params = {name: p.detach() for name, p in model.named_parameters()}

    def local(weights, row):
        eta = torch.func.functional_call(model, weights, (row[None],), strict=True)[0]
        precision = -2 * eta[1]
        mean = eta[0] / precision
        return mean[None]

    grad = torch.vmap(torch.func.jacrev(local), in_dims=(None, 0))(params, inputs)
    return torch.cat([grad[name].flatten(2) for name in params], dim=2)


def _moments_at_mode(model, inputs):
    eta = model(inputs)
    if eta.shape != (len(inputs), 2) or not torch.isfinite(eta).all() or (eta[:, 1] >= 0).any():
        raise ValueError("Expected finite natural parameters with a negative second component")
    precision = -2 * eta[:, 1]
    return eta[:, 0] / precision, precision.reciprocal()


@torch.no_grad()
def analytic_moments(model, posterior, inputs):
    """Return MAP mean, linearized epistemic variance and conditional variance.

    All three outputs have shape (N,). The model must be at the fitted mode.
    KronLaplace applies its fitted covariance directly to the mean Jacobian.
    """
    _check_inputs(inputs)
    parts = []
    for block in inputs.split(256):
        mean, noise = _moments_at_mode(model, block)
        jac = _mean_jacobians(model, block)
        epistemic = posterior.functional_variance(jac)[:, 0, 0]
        if (not torch.isfinite(mean).all() or not torch.isfinite(epistemic).all()
                or not torch.isfinite(noise).all() or (epistemic < 0).any() or (noise <= 0).any()):
            raise FloatingPointError("Invalid posterior predictive moments")
        parts.append((mean, epistemic, noise))
    return tuple(torch.cat(values) for values in zip(*parts))
