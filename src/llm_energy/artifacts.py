"""Portable data locations, canonical output and version-bound calibration."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path

from . import __version__

DATA = Path(__file__).resolve().parent / "data/paper_v5"
CALIBRATION_SCHEMA = "llm_energy_calibration_v1"
KERNELS = (
    "modeling/functions.py",
    "modeling/correction.py",
    "reconstruction/mapping.py",
    "reconstruction/groups.py",
    "reconstruction/patterns.py",
    "reconstruction/aggregation.py",
    "reconstruction/predictor.py",
    "reconstruction/adapter.py",
    "api.py",
    "artifacts.py",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8-sig") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def implementation_signature():
    base = Path(__file__).resolve().parent
    hashes = {name: sha256(base / name) for name in KERNELS}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def load_registry(path=None):
    path = Path(path) if path is not None else DATA / "models_selected.json"
    value = read_json(path)
    if (
        value.get("schema") != "operator_energy_models_v2"
        or not isinstance(value.get("models"), dict)
        or not value["models"]
    ):
        raise ValueError("Expected a nonempty operator_energy_models_v2 JSON registry")
    if value.get("units") != {"time": "ms", "power": "W", "energy": "J"}:
        raise ValueError("Operator-registry units must be ms, W and J")
    return path, value


def make_calibration(
    fit, registry_path, reference_path, training_models, provenance=None
):
    from .reconstruction.aggregation import PROFILE, profile_signature

    return {
        "schema": CALIBRATION_SCHEMA,
        "package_version": __version__,
        "operator_registry_sha256": sha256(registry_path),
        "aggregation_profile": PROFILE,
        "aggregation_signature": profile_signature(PROFILE),
        "implementation_signature": implementation_signature(),
        "reference_sha256": sha256(reference_path),
        "fit": fit,
        "training_models": sorted(training_models),
        "status": "all supplied reference models used for calibration; held-out predictions are separate",
        "provenance": provenance or {},
    }


def validate_calibration(value, registry_path):
    from .reconstruction.aggregation import PROFILE, profile_signature

    if value.get("schema") != CALIBRATION_SCHEMA:
        raise ValueError(
            "Unsupported calibration schema; migrate legacy artefacts explicitly"
        )
    if value.get("package_version") != __version__:
        raise ValueError("Calibration package version mismatch")
    if value.get("operator_registry_sha256") != sha256(registry_path):
        raise ValueError("Calibration operator-registry mismatch")
    if value.get("aggregation_profile") != PROFILE or value.get(
        "aggregation_signature"
    ) != profile_signature(PROFILE):
        raise ValueError("Calibration aggregation-profile mismatch")
    if value.get("implementation_signature") != implementation_signature():
        raise ValueError("Calibration implementation mismatch; verify and recalibrate")
    fit = value.get("fit", {})
    if (
        fit.get("form") != "hN"
        or fit.get("loss") != "mse"
        or fit.get("terms") != ["h_n"]
    ):
        raise ValueError("The adopted predictor requires an hN / mse calibration")
    coefficients = fit.get("coefficients", [])
    if len(coefficients) != 1 or not math.isfinite(float(coefficients[0])):
        raise ValueError("Invalid correction coefficient")
    return float(coefficients[0])
