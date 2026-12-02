"""Shared correction fitting; model-held-out evaluation lives elsewhere."""

import numpy as np
from scipy.optimize import linprog

TERMS = {"hN": ["h_n"], "offset_hN": ["one", "h_n"]}


def design(frame, terms):
    return np.column_stack(
        [
            np.ones(len(frame)) if key == "one" else frame[key].to_numpy(float)
            for key in terms
        ]
    )


def fit_residual(frame, form="hN", loss="mse"):
    if form not in TERMS:
        raise ValueError("Unknown residual form")
    if loss not in {"mse", "mae"}:
        raise ValueError("Unknown calibration loss")
    terms = TERMS[form]
    x = design(frame, terms)
    y = (frame.measured_j - frame.operator_j).to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or len(y) < len(terms):
        raise ValueError("Invalid residual calibration data")
    scale = np.maximum(np.abs(x).max(axis=0), 1.0)
    a = x / scale
    if np.linalg.matrix_rank(a) != len(terms):
        raise ValueError("Residual calibration design is rank deficient")
    if loss == "mse":
        beta = np.linalg.lstsq(a, y, rcond=None)[0]
    else:
        n, d = a.shape
        objective = np.r_[np.zeros(d), np.ones(n)]
        upper = np.vstack(
            [np.column_stack([a, -np.eye(n)]), np.column_stack([-a, -np.eye(n)])]
        )
        solution = linprog(
            objective,
            A_ub=upper,
            b_ub=np.r_[y, -y],
            bounds=[(None, None)] * d + [(0, None)] * n,
            method="highs",
        )
        if not solution.success:
            raise ValueError(f"MAE calibration failed: {solution.message}")
        beta = solution.x[:d]
    coefficients = beta / scale
    return {
        "form": form,
        "loss": loss,
        "terms": terms,
        "coefficients": coefficients.tolist(),
        "rank": int(np.linalg.matrix_rank(a)),
        "condition_number": float(np.linalg.cond(a)),
        "n_training_rows": len(frame),
        "n_training_models": int(frame.model.nunique()) if "model" in frame else None,
    }


def predict_residual(frame, fit):
    return design(frame, fit["terms"]) @ np.asarray(fit["coefficients"], float)
