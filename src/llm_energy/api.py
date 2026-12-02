"""Public offline prediction API; Torch and model exporters are optional."""

from __future__ import annotations

import math

from .artifacts import DATA, load_registry, read_json, sha256, validate_calibration
from .reconstruction.adapter import adapt_graph, GraphRecord
from .reconstruction.aggregation import PROFILE, profile_signature
from .reconstruction.predictor import reconstruct_stage


def predict_records(
    records,
    registry_path=None,
    calibration_path=None,
    corrections=True,
    operators_only=False,
):
    default_registry = registry_path is None
    registry_path, registry = load_registry(registry_path)
    if calibration_path is not None and (operators_only or not corrections):
        raise ValueError(
            "A calibrated correction cannot be combined with an uncorrected diagnostic"
        )
    if calibration_path is None and corrections and not operators_only:
        if not default_registry:
            raise ValueError(
                "A custom registry requires matching calibration or --operators-only"
            )
        calibration_path = DATA / "calibration.json"
    coefficient = 0.0
    if calibration_path is not None:
        coefficient = validate_calibration(read_json(calibration_path), registry_path)
    rows = []
    seen = set()
    for record in records:
        if not isinstance(record, GraphRecord):
            raise TypeError("Expected adapted GraphRecord objects")
        key = record.model.lower(), record.condition
        if key in seen:
            raise ValueError(f"Duplicate model/condition {key}")
        seen.add(key)
        result = reconstruct_stage(
            record.nodes, registry["models"], coefficient, corrections
        )
        if not math.isfinite(result["predicted_j"]) or result["predicted_j"] <= 0:
            raise ValueError("Nonpositive or nonfinite prediction; not clipped")
        result["correction_j"] = result["residual_j"]
        result["prediction_role"] = (
            "calibrated_prediction" if calibration_path else "operator_prediction_only"
        )
        rows.append(
            {
                "model": record.model,
                "condition": record.condition,
                "source": record.source,
                "execution": record.execution,
                **result,
            }
        )
    if not rows:
        raise ValueError("No graph conditions were supplied")
    return {
        "schema": "llm_energy_prediction_v1",
        "status": "offline prediction; not a hardware measurement",
        "configuration_schema": "microbenchmark_nmk_v3",
        "aggregation_profile": PROFILE if corrections else "independent_sum_v3",
        "aggregation_signature": profile_signature(PROFILE) if corrections else None,
        "operator_registry_sha256": sha256(registry_path),
        "calibration_sha256": sha256(calibration_path) if calibration_path else None,
        "correction_applied": calibration_path is not None,
        "conditions": rows,
    }


def predict_graph(
    payload,
    registry_path=None,
    calibration_path=None,
    *,
    condition=None,
    corrections=True,
    operators_only=False,
):
    return predict_records(
        adapt_graph(payload, condition),
        registry_path,
        calibration_path,
        corrections,
        operators_only,
    )
