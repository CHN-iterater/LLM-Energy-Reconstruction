"""Versioned positive operator models. Time: ms, net power: W, energy: J."""

import numpy as np
from scipy.optimize import least_squares, nnls
from scipy.special import expit


def features(x, terms):
    x = np.asarray(x, dtype=float).reshape(-1, 3)
    n, m, k = x.T
    values = {
        "one": np.ones(len(x)),
        "n": n,
        "m": m,
        "k": k,
        "nm": n * m,
        "nk": n * k,
        "mk": m * k,
        "nmk": n * m * k,
        "log_n": np.log2(n),
        "log_m": np.log2(m),
        "log_k": np.log2(np.maximum(k, 1)),
        "log_volume": np.log2(n * m * np.maximum(k, 1)),
        "log_io": np.log2(n * m + n * np.maximum(k, 1) + m * np.maximum(k, 1)),
    }
    return np.column_stack([values[t] for t in terms])


def predict(model, x):
    x = np.asarray(x, dtype=float).reshape(-1, 3)
    if not np.isfinite(x).all() or (x[:, :2] <= 0).any():
        raise ValueError("N and M must be finite positive dimensions")
    terms = model["time"]["terms"] + model["power"].get("terms", [])
    needs_k = model.get("requires_k", False) or any(
        t in {"k", "nk", "mk", "nmk", "log_k", "log_io"} for t in terms
    )
    if needs_k and (x[:, 2] <= 0).any():
        raise ValueError("Matrix reduction dimension K must be positive")
    tm = model["time"]
    if tm.get("kind") == "hinge":
        size = features(x, tm["terms"])[:, 0]
        time = tm["floor"] + tm["slope"] * np.maximum(size - tm["knot"], 0)
    elif tm.get("kind") == "floor":
        time = np.maximum(
            tm["floor"],
            features(x, tm["terms"]) @ np.asarray(tm["coefficients"]) + tm["offset"],
        )
    else:
        time = features(x, tm["terms"]) @ np.asarray(tm["coefficients"])
    power_model = model["power"]
    if power_model["kind"] == "constant":
        power = np.full(len(x), power_model["value"], dtype=float)
    else:
        z = (
            features(x, power_model["terms"]) @ np.asarray(power_model["slopes"])
            + power_model["bias"]
        )
        power = power_model["base"] + power_model["amplitude"] * expit(z)
    return time, power, time * power * 1e-3


def legacy_model(p):
    family = p["operator_type"]
    if family == "constant":
        return {
            "requires_k": False,
            "time": {"terms": ["one"], "coefficients": [float(p["t_avg"])]},
            "power": {"kind": "constant", "value": float(p["P_avg"])},
        }
    if family == "asymmetric":
        terms, coefs = ["one", "n", "m", "nm"], [p["b"], p["aN"], p["aM"], p["aMN"]]
        pterms, slopes = ["log_n", "log_m"], [-p["cN"], -p["cM"]]
    else:
        terms, coefs = ["one", "nmk" if family == "3d" else "nm"], [p["b"], p["a"]]
        pterms, slopes = ["log_volume"], [-p["c"]]
    return {
        "requires_k": family == "3d",
        "time": {"terms": terms, "coefficients": list(map(float, coefs))},
        "power": {
            "kind": "logistic",
            "terms": pterms,
            "slopes": list(map(float, slopes)),
            "base": float(p["Pmin"]),
            "amplitude": float(p["Pmax"]),
            "bias": -float(p["d"]),
        },
    }


def grouped_folds(x, n_splits=5, seed=20261118):
    _, inverse = np.unique(np.asarray(x), axis=0, return_inverse=True)
    ngroups = inverse.max() + 1
    n_splits = min(n_splits, ngroups)
    if n_splits < 2:
        raise ValueError("At least two distinct configurations are required")
    perm = np.random.default_rng(seed).permutation(ngroups)
    labels = np.empty(ngroups, dtype=int)
    labels[perm] = np.arange(ngroups) % n_splits
    return labels[inverse]


def configuration_weights(x):
    _, inverse, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse]


def model_terms(family, variant):
    if variant == "axis_2d":
        return ["one", "n", "m", "nm"], ["log_n", "log_m"]
    if variant in {"shape_memory", "shape_full", "shape_power"}:
        if family != "3d":
            raise ValueError("Shape variants require 3d operator data")
        time = (
            ["one", "nmk"]
            if variant == "shape_power"
            else ["one", "nmk", "nm", "nk", "mk"]
        )
        if variant == "shape_full":
            time += ["n", "m", "k"]
        return time, ["log_volume", "log_io"]
    if variant == "size_proxy":
        return ["one", "nm"], ["log_volume"]
    if family == "constant":
        return ["one"], []
    if family == "asymmetric":
        return ["one", "n", "m", "nm"], ["log_n", "log_m"]
    return ["one", "nmk" if family == "3d" else "nm"], ["log_volume"]


def fit_model(x, observed_t, observed_p, family, variant="compatible"):
    x = np.asarray(x, dtype=float)
    t, p = np.asarray(observed_t, dtype=float), np.asarray(observed_p, dtype=float)
    if (
        not np.isfinite(x).all()
        or (x[:, :2] <= 0).any()
        or (t <= 0).any()
        or (p <= 0).any()
    ):
        raise ValueError("Nonpositive or nonfinite calibration data")
    if family == "3d" and (x[:, 2] <= 0).any():
        raise ValueError("3d calibration requires positive K")
    tt, pt = model_terms(family, variant)
    w = configuration_weights(x)
    sw = np.sqrt(w)
    a = features(x, tt)
    scale = np.maximum(a.max(axis=0), 1)
    a = a / scale
    initial = nnls(a / t[:, None] * sw[:, None], sw, maxiter=500)[0]

    # Relative NNLS initializes a positive model; robust log residuals balance scales.
    def objective(b):
        return np.log(np.maximum(a @ b, 1e-15) / t) * sw

    fit = least_squares(
        objective,
        np.maximum(initial, 1e-12),
        bounds=(0, np.inf),
        loss="soft_l1",
        f_scale=0.1,
        x_scale="jac",
        max_nfev=250,
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
    )
    time = {"terms": tt, "coefficients": (fit.x / scale).tolist()}
    if variant == "hinge":
        term = "nmk" if family == "3d" else "nm"
        volume = features(x, [term])[:, 0]
        vmax = volume.max()
        v = volume / vmax
        slope = float((fit.x / scale)[tt.index(term)]) * vmax

        def hinge_objective(b):
            pred = b[0] + b[1] * np.maximum(v - b[2], 0)
            return np.log(np.maximum(pred, 1e-15) / t) * sw

        fits = []
        for knot in [0.001, 0.01, 0.05]:
            guess = [max(np.quantile(t, 0.25), 1e-8), max(slope, 1e-8), knot]
            f = least_squares(
                hinge_objective,
                guess,
                bounds=([1e-12, 0, 0], [np.inf, np.inf, 0.999]),
                loss="soft_l1",
                f_scale=0.1,
                x_scale="jac",
                max_nfev=300,
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
            )
            fits.append(f)
        fit = min(fits, key=lambda f: f.cost)
        time = {
            "kind": "hinge",
            "terms": [term],
            "floor": float(fit.x[0]),
            "slope": float(fit.x[1] / vmax),
            "knot": float(fit.x[2] * vmax),
        }
    if variant == "asym_floor":
        if family != "asymmetric":
            raise ValueError("asym_floor requires asymmetric data")
        terms = ["n", "m", "nm"]
        raw = features(x, terms)
        normal = raw.max(axis=0)
        design = raw / normal
        coefs = dict(zip(time["terms"], time["coefficients"]))
        initial = np.array([coefs[t] * s for t, s in zip(terms, normal)])

        def floor_objective(b):
            pred = np.maximum(b[0], design @ b[1:4] + b[4])
            return np.log(np.maximum(pred, 1e-15) / t) * sw

        guesses = [
            np.r_[np.quantile(t, 0.25), np.maximum(initial, 1e-9), shift]
            for shift in [0.0, -0.05 * t.max()]
        ]
        # A max() floor can leave all large-axis derivatives inactive at a bad
        # initial point. Initialize the affine branch from the upper-time region
        # as well, using training records only, so this branch can become active.
        for quantile in [0.5, 0.8]:
            active = t > max(np.quantile(t, quantile), t.min() * 1.01)
            if active.sum() >= 4:
                affine = np.column_stack([design[active], np.ones(active.sum())])
                solution = np.linalg.lstsq(affine, t[active], rcond=None)[0]
                guesses.append(
                    np.r_[
                        np.quantile(t, 0.25),
                        np.maximum(solution[:3], 1e-9),
                        np.clip(solution[3], -9 * t.max(), 9 * t.max()),
                    ]
                )
        fits = []
        for guess in guesses:
            f = least_squares(
                floor_objective,
                guess,
                bounds=(
                    [1e-12, 0, 0, 0, -10 * t.max()],
                    [np.inf, np.inf, np.inf, np.inf, 10 * t.max()],
                ),
                loss="soft_l1",
                f_scale=0.1,
                x_scale="jac",
                max_nfev=400,
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
            )
            fits.append(f)
        fit = min(fits, key=lambda f: f.cost)
        time = {
            "kind": "floor",
            "terms": terms,
            "floor": float(fit.x[0]),
            "coefficients": (fit.x[1:4] / normal).tolist(),
            "offset": float(fit.x[4]),
        }
    if not pt or np.std(np.log(p)) < 1e-8:
        power = {
            "kind": "constant",
            "value": float(np.exp(np.average(np.log(p), weights=w))),
        }
    else:
        a = features(x, pt)
        center, scale = a.mean(axis=0), np.maximum(a.std(axis=0), 1)
        z = (a - center) / scale
        low, high = np.quantile(p, [0.1, 0.9])
        initial = np.r_[max(low, 1e-3), max(high - low, 1), 0.0, np.full(len(pt), 2.0)]
        lb = np.r_[0.0, 0.0, -300.0, np.zeros(len(pt))]
        ub = np.r_[p.max() * 1.1, p.max() * 2, 300.0, np.full(len(pt), 30.0)]

        def objective(b):
            pred = b[0] + b[1] * expit(b[2] + z @ b[3:])
            return np.log(np.maximum(pred, 1e-12) / p) * sw

        fits = []
        for shift in [0.0, -2.0]:
            guess = initial.copy()
            guess[2] = shift
            f = least_squares(
                objective,
                guess,
                bounds=(lb, ub),
                loss="soft_l1",
                f_scale=0.1,
                max_nfev=250,
                ftol=1e-8,
                xtol=1e-8,
                gtol=1e-8,
            )
            fits.append(f)
        fit = min(fits, key=lambda v: v.cost)
        slopes = fit.x[3:] / scale
        power = {
            "kind": "logistic",
            "terms": pt,
            "base": float(fit.x[0]),
            "amplitude": float(fit.x[1]),
            "bias": float(fit.x[2] - center @ slopes),
            "slopes": slopes.tolist(),
        }
    result = {
        "variant": variant,
        "family": family,
        "requires_k": family == "3d",
        "time": time,
        "power": power,
        "calibration_range": {
            "min": x.min(axis=0).tolist(),
            "max": x.max(axis=0).tolist(),
        },
        "n_records": len(x),
        "n_configurations": len(np.unique(x, axis=0)),
        "objective": "configuration-weighted soft_l1 log residuals; f_scale=0.1; nonnegative coefficients",
    }
    predict(result, x)  # Check serialization schema and input domain before returning.
    return result


def metrics(observed, predicted):
    a, b = np.asarray(observed), np.asarray(predicted)
    if (a <= 0).any() or (b <= 0).any() or not np.isfinite(a + b).all():
        raise ValueError("Metrics require positive finite values")
    err = np.abs(b - a)
    ape = err / a * 100
    return {
        "n": len(a),
        "mape_pct": float(ape.mean()),
        "mdape_pct": float(np.median(ape)),
        "wape_pct": float(err.sum() / a.sum() * 100),
        "mae": float(err.mean()),
        "log_rmse": float(np.sqrt(np.mean(np.log(b / a) ** 2))),
    }
