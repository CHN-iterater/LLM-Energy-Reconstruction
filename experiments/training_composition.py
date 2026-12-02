"""Five-model training composition and correction-form sensitivity."""

import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd
import numpy as np

from llm_energy.artifacts import DATA
from llm_energy.modeling.correction import fit_residual, predict_residual


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATA / "expected_predictions.csv")
    frame = frame[["model", "condition", "operator_j", "h_n", "measured_j"]]
    models = sorted(frame.model.unique())
    composition = []
    for training_models in combinations(models, 5):
        train = frame[frame.model.isin(training_models)]
        test = frame[~frame.model.isin(training_models)].copy()
        fit = fit_residual(train)
        test["predicted_j"] = test.operator_j + predict_residual(test, fit)
        test["training_models"] = ";".join(training_models)
        test["coefficient"] = fit["coefficients"][0]
        composition.extend(test.to_dict("records"))
    forms = []
    for form in ["hN", "offset_hN"]:
        for loss in ["mse", "mae"]:
            for model in models:
                train = frame[frame.model.ne(model)]
                test = frame[frame.model.eq(model)].copy()
                fit = fit_residual(train, form, loss)
                test["predicted_j"] = test.operator_j + predict_residual(test, fit)
                test["form"], test["loss"] = form, loss
                test["coefficients"] = str(fit["coefficients"])
                forms.extend(test.to_dict("records"))
    pd.DataFrame(composition).to_csv(
        output / "five_model_training_predictions.csv", index=False
    )
    pd.DataFrame(forms).to_csv(output / "correction_form_predictions.csv", index=False)
    # Reproduce the six polynomial alternatives using training-fold scaling.
    polynomial_rows, polynomial_fits = [], []
    z = frame.h_n.to_numpy(float)
    y = frame.measured_j.to_numpy(float)
    op = frame.operator_j.to_numpy(float)
    for degree in [1, 2, 3]:
        for intercept in [False, True]:
            powers = list(range(0 if intercept else 1, degree + 1))
            for model in models + ["all_models"]:
                train = (
                    np.ones(len(frame), dtype=bool)
                    if model == "all_models"
                    else frame.model.ne(model).to_numpy()
                )
                test = (
                    np.ones(len(frame), dtype=bool) if model == "all_models" else ~train
                )
                scale = float(max(z[train]))
                design = np.column_stack([(z / scale) ** power for power in powers])
                coefficients = np.linalg.lstsq(
                    design[train], y[train] - op[train], rcond=None
                )[0]
                polynomial_fits.append(
                    {
                        "degree": degree,
                        "intercept": intercept,
                        "held_out_model": model,
                        "training_scale": scale,
                        "powers": str(powers),
                        "coefficients": str(coefficients.tolist()),
                    }
                )
                predicted = op[test] + design[test] @ coefficients
                for index, value in zip(np.flatnonzero(test), predicted):
                    polynomial_rows.append(
                        {
                            "model": frame.iloc[index].model,
                            "condition": frame.iloc[index].condition,
                            "degree": degree,
                            "intercept": intercept,
                            "prediction_role": (
                                "all_reference_calibration"
                                if model == "all_models"
                                else "held_out_model_prediction"
                            ),
                            "predicted_j": float(value),
                            "measured_j": float(y[index]),
                        }
                    )
    pd.DataFrame(polynomial_rows).to_csv(
        output / "polynomial_predictions.csv", index=False
    )
    pd.DataFrame(polynomial_fits).to_csv(output / "polynomial_fits.csv", index=False)
    return {
        "training_compositions": 21,
        "held_out_model_composition_cases": 42,
        "polynomial_held_out_fits": 42,
        "polynomial_all_reference_fits": 6,
        "evaluation": "sensitivity analysis, not model selection",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
