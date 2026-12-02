"""English tabular views of mapped calls and independent operator predictions."""

import json

import numpy as np
import pandas as pd

from .artifacts import load_registry, sha256
from .modeling.functions import predict
from .reconstruction.predictor import call_configuration

CONFIGURATION_SCHEMA = "microbenchmark_nmk_v3"


def extract_operators(records):
    rows = []
    for record in records:
        for node in record.nodes:
            key, dimensions, mapping = call_configuration(node)
            rows.append(
                {
                    "model": record.model,
                    "condition": record.condition,
                    "op_id": node["op_id"],
                    "operator": key,
                    "source_operator": node["op_type"],
                    "N": dimensions[0],
                    "M": dimensions[1],
                    "K": dimensions[2],
                    "count": 1,
                    "configuration_schema": CONFIGURATION_SCHEMA,
                    "mapping": json.dumps(mapping, ensure_ascii=False, sort_keys=True),
                }
            )
    if not rows:
        raise ValueError("No mapped operator calls")
    return pd.DataFrame(rows)


def estimate_table(frame, registry_path=None):
    if (
        "configuration_schema" not in frame
        or not frame.configuration_schema.eq(CONFIGURATION_SCHEMA).all()
    ):
        raise ValueError("Regenerate the operator table using microbenchmark_nmk_v3")
    path, registry = load_registry(registry_path)
    result = frame.copy()
    counts = pd.to_numeric(result["count"], errors="raise").to_numpy(float)
    if (
        not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts != np.floor(counts)).any()
    ):
        raise ValueError("Call counts must be finite nonnegative integers")
    time, power, energy = (
        np.empty(len(frame)),
        np.empty(len(frame)),
        np.empty(len(frame)),
    )
    for key, indices in result.groupby("operator").indices.items():
        if key not in registry["models"]:
            raise ValueError(f"Uncalibrated operator {key}")
        x = result.iloc[indices][["N", "M", "K"]].to_numpy(float)
        time[indices], power[indices], energy[indices] = predict(
            registry["models"][key], x
        )
    result["time_ms"], result["net_power_w"], result["per_call_j"] = time, power, energy
    result["total_j"] = energy * counts
    result["operator_registry_sha256"] = sha256(path)
    result["prediction_role"] = (
        "independent_operator_sum_without_structure_or_empirical_corrections"
    )
    return result
