"""Generate a fictional benchmark for exercising the complete workflow.

No coefficient, observation or checkpoint in this example comes from a fit.
The MPHBNN columns use an analytic stand-in and illustrative standard deviations.
Scores on this example do not measure trained model performance.
"""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .constitutive import Material
from .data import COLUMNS, QUERY, TRAIN, write_table
from .networks import demo_weights


def _response(strain, rate, temp):
    """Synthetic flow stress in MPa and a strain-dependent noise scale."""
    heat = (temp - 300.0) / 1200.0
    strength = 630.0 + 490.0 * (1.0 - np.exp(-6.0 * strain))
    rate_gain = 1.0 + 0.035 * np.log1p(rate / 50.0)
    mean = strength * rate_gain * (1.0 - 0.68 * heat**1.3)
    sigma = 5.0 + 14.0 * strain + 10.0 * heat
    return mean, sigma


def _training_rows(rng, n, *, coarse):
    """Use independent continuous designs for the two training fidelities."""
    strain = rng.uniform(0.005, 0.48, n)
    rate = rng.uniform(20.0, 6000.0, n)
    temp = rng.uniform(305.0, 1100.0, n)
    mean, sigma = _response(strain, rate, temp)
    if coarse:
        # A biased approximation with a simpler strain dependence.
        stress = 0.91 * mean + 80.0 * strain + 25.0
    else:
        stress = mean + rng.normal(0.0, sigma)
    return zip(strain, rate, temp, stress)


def generate_demo(folder, seed=42):
    """Write test cases, independent training tables and untrained networks."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    material = Material(
        a=540.0, b=820.0, n=0.48, c=0.038, m=1.75,
        za_a=620.0, za_b=690.0, za_n=0.42, za_c3=0.00039, za_c4=0.000082,
        poly_c3=0.18, poly_c4=0.11, rate_ref=40.0, temp_ref=300.0,
        temp_melt=1500.0, modulus_ref=125000.0, nu=0.31, nu_ref=0.31,
    )
    conditions = [
        (80, 340), (420, 630), (960, 890), (1750, 460),
        (2850, 780), (3800, 1000), (5300, 540),
    ]
    rows, moduli = [], {}
    strain = np.linspace(0.01, 0.45, 64)
    for i, (rate, temp) in enumerate(conditions, 1):
        case_id = f"A{i:02d}"
        moduli[case_id] = material.modulus_ref * (1.0 - 0.0003 * (temp - material.temp_ref))
        mean, sigma = _response(strain, rate, temp)
        observed = mean + rng.normal(0.0, sigma)
        proxy = mean + 0.6 * sigma * np.sin(11.0 * strain + i)
        rows.extend(
            (case_id, x, rate, temp, y, p, std)
            for x, y, p, std in zip(strain, observed, proxy, sigma)
        )

    config = {"material": asdict(material), "modulus_mpa": moduli}
    (folder / "parameters.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    write_table(folder / "cases.csv", COLUMNS, rows)
    write_table(folder / "query.csv", QUERY, (row[:len(QUERY)] for row in rows))
    write_table(folder / "low.csv", TRAIN, _training_rows(rng, 512, coarse=True))
    write_table(folder / "high.csv", TRAIN, _training_rows(rng, 192, coarse=False))
    demo_weights(folder / "networks.npz", seed=seed)
