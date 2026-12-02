"""Portable paper-archive replay, using only bundled inputs and no GPU."""

import math
import re

import numpy as np
import pandas as pd

from .api import predict_records
from .artifacts import DATA, read_json, sha256
from .evaluation import leave_model_out
from .measurement.conversion import forward_reference
from .modeling.correction import fit_residual
from .reconstruction.adapter import discover_graphs, load_records


def verify_paper():
    manifest = read_json(DATA / "input_manifest.json")
    for name, digest in manifest["bundled_sha256"].items():
        if sha256(DATA / name) != digest:
            raise ValueError(f"Bundled input hash mismatch: {name}")
    registry = read_json(DATA / "models_selected.json")
    if registry["data_sha256"] != sha256(DATA / "operator_scans.csv"):
        raise ValueError("Operator scan provenance mismatch")
    scan = pd.read_csv(DATA / "operator_scans.csv")
    if (
        len(scan) != 1368
        or scan.formula_key.nunique() != len(registry["models"])
        or len(registry["models"]) != 26
    ):
        raise ValueError("Unexpected scan/function inventory")
    expected = pd.read_csv(DATA / "expected_predictions.csv")
    records = load_records(discover_graphs(DATA / "graphs"))
    prediction = predict_records(records)
    errors, rows = [], []
    for row in prediction["conditions"]:
        match = expected[
            expected.model.eq(row["model"].lower())
            & expected.condition.eq(row["condition"])
        ]
        if len(match) != 1:
            raise ValueError("Unexpected prediction condition")
        target = match.iloc[0]
        for key, old in [
            ("initial_j", "initial_j"),
            ("operator_j", "operator_j"),
            ("predicted_j", "fullfit_prediction_j"),
        ]:
            error = abs(row[key] - float(target[old]))
            if error >= 1e-12:
                raise ValueError(f"Numerical replay mismatch for {row['model']}:{key}")
            errors.append(error)
        members = [member for group in row["groups"] for member in group["members"]]
        if len(members) != len(set(members)) or set(members) != {
            call["op_id"] for call in row["calls"]
        }:
            raise ValueError("Energy groups do not partition calls")
        if not math.isclose(
            sum(group["energy_j"] for group in row["groups"]),
            row["operator_j"],
            abs_tol=1e-12,
        ):
            raise ValueError("Group energy sum mismatch")
        rows.append(
            {
                "model": row["model"].lower(),
                "condition": row["condition"],
                "initial_j": row["initial_j"],
                "operator_j": row["operator_j"],
                "h_n": row["h_n"],
                "measured_j": float(target.measured_j),
            }
        )
    if len(rows) != len(expected) or len(rows) != 14:
        raise ValueError("Missing replay conditions")
    held_out = leave_model_out(pd.DataFrame(rows))
    aligned = held_out.merge(
        expected[["model", "condition", "lomo_prediction_j"]], on=["model", "condition"]
    )
    if not np.allclose(
        aligned.predicted_j, aligned.lomo_prediction_j, rtol=0, atol=1e-12
    ):
        raise ValueError("Held-out model predictions changed")
    window_count = 0
    for timestamp_path in sorted((DATA / "windows").glob("*_timestamps.txt")):
        model = timestamp_path.name.removesuffix("_timestamps.txt")
        times, values = {}, {}
        for line in timestamp_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 2:
                continue
            key, value = parts
            if ":" in key:
                times[value] = sum(
                    float(x) * scale for x, scale in zip(key.split(":"), [3600, 60, 1])
                )
            else:
                try:
                    values[key] = float(value)
                except ValueError:
                    pass
        summary = (DATA / "windows" / f"{model}_summary.txt").read_text(
            encoding="utf-8"
        )
        means = re.search(r"GPU time: Prefill=([\d.]+)ms, Decode=([\d.]+)ms", summary)
        idle = (
            values["idle_before_end_energy_j"] - values["idle_before_start_energy_j"]
        ) / (times["idle_before_end"] - times["idle_before_start"])
        for phase, condition, mean_ms in zip(
            ["prefill", "decode"],
            ["full_prompt_no_cache", "single_token_probe_no_cache"],
            map(float, means.groups()),
        ):
            event_ms = values[phase + "_gpu_us"] / 1000
            lower, upper = math.ceil(event_ms / (mean_ms + 0.00501)), math.floor(
                event_ms / (mean_ms - 0.00501)
            )
            if lower != 100 or upper != 100:
                raise ValueError("Archived repeat count is not uniquely 100")
            delta = values[phase + "_end_energy_j"] - values[phase + "_start_energy_j"]
            wall = times[phase + "_end"] - times[phase + "_start"]
            measured = forward_reference(delta, idle, wall, event_ms / 1000, 100)[
                "adjusted_per_forward_j"
            ]
            target = expected[
                expected.model.eq(model) & expected.condition.eq(condition)
            ].iloc[0]
            if abs(round(measured, 2) - float(target.measured_j)) > 1e-12:
                raise ValueError("Archived window reference changed")
            window_count += 1
    if window_count != 14:
        raise ValueError("Missing archived measurement windows")
    return {
        "status": "passed",
        "models": len({r.model.lower() for r in records}),
        "conditions": len(rows),
        "graph_calls": sum(len(r.nodes) for r in records),
        "function_entries": len(registry["models"]),
        "scan_records": len(scan),
        "window_references_verified": window_count,
        "max_prediction_difference_j": max(errors),
        "held_out_mae_j": float(abs(aligned.predicted_j - aligned.measured_j).mean()),
        "coefficient": fit_residual(pd.DataFrame(rows))["coefficients"][0],
        "scope": "offline archived replay; no new GPU measurement or operator refit",
    }
