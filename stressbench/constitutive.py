"""Four constitutive laws with material coefficients supplied by the caller."""

from dataclasses import dataclass, fields
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class Material:
    """Model coefficients in MPa, kelvin and inverse seconds."""

    a: float
    b: float
    n: float
    c: float
    m: float
    za_a: float
    za_b: float
    za_n: float
    za_c3: float
    za_c4: float
    poly_c3: float
    poly_c4: float
    rate_ref: float
    temp_ref: float
    temp_melt: float
    modulus_ref: float
    nu: float
    nu_ref: float

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not isfinite(value):
                raise ValueError(f"Invalid material coefficient: {field.name}")
        if min(self.rate_ref, self.modulus_ref, self.temp_ref, self.m) <= 0:
            raise ValueError("References and thermal exponent must be positive")
        if self.temp_melt <= self.temp_ref or min(self.nu, self.nu_ref) <= -1:
            raise ValueError("Invalid temperature span or Poisson ratio")


def constitutive(x, modulus_mpa, material):
    """Return stress predictions for rows [strain, rate in 1/s, temperature in K]."""
    p = material
    strain, rate, temp = np.asarray(x, dtype=np.float64).T
    if not np.isfinite(modulus_mpa) or modulus_mpa <= 0:
        raise ValueError("Each condition requires a positive elastic modulus")
    eps = np.maximum(strain, 1e-8)
    log_rate = np.log(np.maximum(rate / p.rate_ref, 1e-8))
    span = p.temp_melt - p.temp_ref
    theta = np.clip((temp - p.temp_ref) / span, 0.0, 1.0)
    base = (p.a + p.b * eps**p.n) * (1 + p.c * log_rate)
    ratio = (modulus_mpa / p.modulus_ref) * (1 + p.nu_ref) / (1 + p.nu)
    cooling = (p.temp_melt - temp) / span
    za = (p.za_a + p.za_b * eps**p.za_n) * np.exp(
        temp * (p.za_c4 * log_rate - p.za_c3)
    )
    # The Poly variant uses a different numerical floor from the JC family.
    poly_log_rate = np.log(np.maximum(rate / p.rate_ref, 1e-12))
    hardening = p.a + p.b * np.maximum(strain, 1e-12)**p.n
    rate_factor = 1 + p.poly_c3 * temp / p.temp_ref * np.tanh(p.poly_c4 * poly_log_rate)
    return {
        "Poly": hardening * rate_factor * np.sqrt(np.maximum(ratio * cooling, 1e-12)),
        "JC": base * (1 - theta**p.m),
        "JC-W": base * np.sqrt(ratio * np.maximum(cooling, 1e-8)),
        "JC-ZA": za,
    }
