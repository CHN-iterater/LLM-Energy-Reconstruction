"""Calibration and model-held-out evaluation with disjoint result artefacts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .api import predict_records
from .artifacts import load_registry, make_calibration, write_json
from .modeling.correction import fit_residual, predict_residual


def scores(observed, predicted):
    y, p = np.asarray(observed, float), np.asarray(predicted, float)
    if (
        len(y) == 0
        or y.shape != p.shape
        or not np.isfinite(y + p).all()
        or (y <= 0).any()
    ):
        raise ValueError("Metrics require aligned finite data and positive references")
    error = abs(p - y)
    return {
        "mae_j": float(error.mean()),
        "rmse_j": float(np.sqrt(np.mean(error**2))),
        "mape_pct": float(np.mean(error / y) * 100),
        "wape_pct": float(error.sum() / y.sum() * 100),
        "nonpositive_predictions": int((p <= 0).sum()),
    }


def matched_conditions(records, reference_path, registry_path=None):
    references = pd.read_csv(reference_path)
    required = {"model", "condition", "measured_j"}
    if not required.issubset(references):
        raise ValueError(f"References require columns {sorted(required)}")
    references = references[list(required)].copy()
    references["model"] = references.model.str.lower()
    if references.duplicated(["model", "condition"]).any():
        raise ValueError("Duplicate reference model/condition")
    y = pd.to_numeric(references.measured_j, errors="raise").to_numpy(float)
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Reference energy must be finite and positive")
    result = predict_records(records, registry_path, operators_only=True)
    rows = pd.DataFrame(
        [
            {
                key: row[key]
                for key in [
                    "model",
                    "condition",
                    "initial_j",
                    "operator_j",
                    "h_n",
                    "n_calls",
                ]
            }
            for row in result["conditions"]
        ]
    )
    rows["model"] = rows.model.str.lower()
    a = set(zip(rows.model, rows.condition))
    b = set(zip(references.model, references.condition))
    if a != b:
        raise ValueError(
            f"Graph/reference condition mismatch: graphs_only={a-b}, references_only={b-a}"
        )
    return rows.merge(references, on=["model", "condition"], validate="one_to_one")


def calibrate(records, reference_path, output, registry_path=None):
    path, _ = load_registry(registry_path)
    frame = matched_conditions(records, reference_path, registry_path)
    fit = fit_residual(frame)
    artefact = make_calibration(fit, path, reference_path, frame.model.unique())
    write_json(output, artefact)
    return artefact


def leave_model_out(frame):
    if frame.model.nunique() < 2:
        raise ValueError("At least two models are needed for model-held-out evaluation")
    result = []
    for model in sorted(frame.model.unique()):
        train = frame[frame.model.ne(model)]
        test = frame[frame.model.eq(model)].copy()
        fit = fit_residual(train)
        test["correction_j"] = predict_residual(test, fit)
        test["predicted_j"] = test.operator_j + test.correction_j
        test["coefficient"] = fit["coefficients"][0]
        test["calibration_models"] = ";".join(sorted(train.model.unique()))
        test["prediction_role"] = "held_out_model_prediction"
        result.extend(test.to_dict("records"))
    return pd.DataFrame(result)


def evaluate(records, reference_path, output, registry_path=None):
    from pathlib import Path

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = matched_conditions(records, reference_path, registry_path)
    held_out = leave_model_out(frame)
    # A scale-only baseline uses the same held-out models and references.
    scale = []
    for row in held_out.itertuples():
        train = frame[frame.model.ne(row.model)]
        z = train.h_n.to_numpy(float)
        denominator = float(z @ z)
        if denominator <= 0:
            raise ValueError("Scale-only baseline requires positive structural scale")
        a = float(z @ train.measured_j.to_numpy(float) / denominator)
        scale.append(a * row.h_n)
    held_out["scale_only_j"] = scale
    path, _ = load_registry(registry_path)
    fit = fit_residual(frame)
    fullfit = frame.copy()
    fullfit["correction_j"] = predict_residual(fullfit, fit)
    fullfit["predicted_j"] = fullfit.operator_j + fullfit.correction_j
    fullfit["prediction_role"] = "all_reference_calibration"
    held_out.to_csv(output / "held_out_predictions.csv", index=False)
    fullfit.to_csv(output / "calibration_predictions.csv", index=False)
    write_json(
        output / "calibration.json",
        make_calibration(fit, path, reference_path, frame.model.unique()),
    )
    summary = {
        "schema": "llm_energy_evaluation_v1",
        "models": int(frame.model.nunique()),
        "conditions": len(frame),
        "protocol": "leave one model out, all conditions of that model held out together",
        "held_out": scores(held_out.measured_j, held_out.predicted_j),
        "scale_only_held_out": scores(held_out.measured_j, held_out.scale_only_j),
        "independent_sum": scores(frame.measured_j, frame.initial_j),
        "operators_without_correction": scores(frame.measured_j, frame.operator_j),
        "all_reference_calibration": scores(fullfit.measured_j, fullfit.predicted_j),
    }
    write_json(output / "metrics.json", summary)
    return summary
