"""Portable inputs. Condition IDs are labels, never a source of physical values."""

import csv
import json
import re
from pathlib import Path

import numpy as np

from .constitutive import Material

FEATURES = ("strain", "rate_s", "temperature_k")
TRAIN = (*FEATURES, "stress_mpa")
QUERY = ("case_id", *TRAIN)
COLUMNS = (*QUERY, "mphbnn_mpa", "predictive_std_mpa")
COMPONENTS = ("epistemic_std_mpa", "aleatoric_std_mpa")


def write_table(path, header, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def read_rows(path, fields, *, optional_tail=()):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = tuple(next(reader, ()))
        if header not in (tuple(fields), (*fields, *optional_tail)):
            raise ValueError(f"{path.name}: expected columns {', '.join(fields)}")
        for line, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(f"{path.name}:{line}: wrong number of columns")
            yield row


def _matrix(rows, name):
    values = np.asarray(rows, dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"{name}: expected finite, non-empty data")
    if (values[:, 1:3] <= 0).any():
        raise ValueError(f"{name}: rate and absolute temperature must be positive")
    return values


def read_training(path):
    return _matrix(list(read_rows(path, TRAIN)), path)


def read_cases(path, *, predictions=True):
    groups = {}
    for key, *row in read_rows(path, COLUMNS if predictions else QUERY,
                               optional_tail=COMPONENTS if predictions else ()):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", key):
            raise ValueError(f"Invalid case ID: {key!r}")
        groups.setdefault(key, []).append(row)
    if not groups:
        raise ValueError(f"{path}: no cases")
    for key, rows in groups.items():
        a = _matrix(rows, key)
        if not np.allclose(a[:, 1:3], a[0, 1:3], rtol=1e-7, atol=0):
            raise ValueError(f"{key}: mixed strain rates or temperatures")
        if predictions and (a[:, 5] < 0).any():
            raise ValueError(f"{key}: negative predictive standard deviation")
        if predictions and a.shape[1] == 8:
            if (a[:, 6:8] < 0).any():
                raise ValueError(f"{key}: negative component standard deviation")
            if not np.allclose(a[:, 5], np.hypot(a[:, 6], a[:, 7]), rtol=1e-6, atol=0):
                raise ValueError(f"{key}: total and component standard deviations disagree")
        yield key, a


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate configuration key: {key}")
        obj[key] = value
    return obj


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(config, dict) or set(config) != {"material", "modulus_mpa"}:
        raise ValueError("Expected material and modulus_mpa")
    try:
        material = Material(**config["material"])
    except TypeError as exc:
        raise ValueError(f"Invalid material: {exc}") from exc
    moduli = config["modulus_mpa"]
    if not isinstance(moduli, dict) or not moduli:
        raise ValueError("Expected a modulus mapping by case ID")
    for item in moduli.values():
        if type(item) not in (float, int) or not np.isfinite(item) or item <= 0:
            raise ValueError("Elastic moduli must be finite and positive")
    return material, moduli
