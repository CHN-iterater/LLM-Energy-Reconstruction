"""Fit versioned operator registries with configuration-group model selection."""

from pathlib import Path

import numpy as np
import pandas as pd

from llm_energy.artifacts import sha256, write_json
from .functions import fit_model, predict
from .selection import choose_variant


def fit_operators(data_path, output, *, seed=20261118, keys=None):
    data_path, output = Path(data_path), Path(output)
    data = pd.read_csv(data_path)
    required = {"formula_key", "family", "N", "M", "K", "observed_t_ms", "observed_p_w"}
    if not required.issubset(data):
        raise ValueError(f"Scan data requires {sorted(required)}")
    if keys:
        missing = set(keys) - set(data.formula_key)
        if missing:
            raise ValueError(f"Unknown requested formula keys {missing}")
        data = data[data.formula_key.isin(keys)].copy()
    if data.empty:
        raise ValueError("No operator calibration records")
    models, trace, rows = {}, [], []
    for key, frame in data.groupby("formula_key", sort=True):
        families = frame.family.unique()
        if len(families) != 1 or families[0] not in {
            "3d",
            "symmetric",
            "asymmetric",
            "constant",
        }:
            raise ValueError(f"Expected one supported function family for {key}")
        family = families[0]
        x = frame[["N", "M", "K"]].to_numpy(float)
        t = frame.observed_t_ms.to_numpy(float)
        p = frame.observed_p_w.to_numpy(float)
        if (
            not np.isfinite(x).all()
            or not np.isfinite(t + p).all()
            or (t <= 0).any()
            or (p <= 0).any()
        ):
            raise ValueError(f"Nonpositive or nonfinite measurements for {key}")
        variants = ["compatible"]
        if family == "3d":
            variants += ["hinge", "shape_power", "shape_memory", "shape_full"]
        elif family == "symmetric":
            variants += ["hinge"] + (["axis_2d"] if key == "TRANSPOSE" else [])
        elif family == "asymmetric":
            variants += ["asym_floor"]
        elif key == "TRANSPOSE2RESHAPE":
            variants += ["size_proxy"]
        selected = choose_variant(
            x,
            t,
            p,
            family,
            variants,
            seed + 999,
            trace,
            {"formula_key": key, "selection_role": "full_refit_selection"},
        )
        model = fit_model(x, t, p, family, selected)
        models[key] = model
        time, power, energy = predict(model, x)
        rows.extend(
            {
                "formula_key": key,
                "source_row": int(frame.iloc[i].get("source_row", i)),
                "observed_t_ms": float(t[i]),
                "observed_p_w": float(p[i]),
                "observed_e_j": float(t[i] * p[i] * 1e-3),
                "predicted_t_ms": float(time[i]),
                "predicted_p_w": float(power[i]),
                "predicted_e_j": float(energy[i]),
                "evaluation": "full_data_fit_not_held_out",
            }
            for i in range(len(frame))
        )
    registry = {
        "schema": "operator_energy_models_v2",
        "units": {"time": "ms", "power": "W", "energy": "J"},
        "seed": seed,
        "inner_folds": 3,
        "grouping": "exact N,M,K within each formula; duplicate configurations never cross folds",
        "model_selection": "inner log-energy RMSE; simplest within 2% of best",
        "data_sha256": sha256(data_path),
        "selected_keys": sorted(models),
        "status": "operator fitting; no outer-fold performance claim",
        "models": models,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "models_selected.json", registry)
    pd.DataFrame(trace).to_csv(output / "selection_trace.csv", index=False)
    pd.DataFrame(rows).to_csv(output / "fit_predictions.csv", index=False)
    return {
        "functions": len(models),
        "records": len(data),
        "registry": str(output / "models_selected.json"),
    }
