import numpy as np
import pandas as pd
import pytest

from llm_energy.artifacts import DATA
from llm_energy.evaluation import leave_model_out, matched_conditions
from llm_energy.modeling.functions import grouped_folds, fit_model, predict
from llm_energy.reconstruction.adapter import discover_graphs, load_records
from llm_energy.reporting import estimate_table, extract_operators


def test_held_out_model_has_no_conditions_in_training():
    frame = pd.DataFrame(
        {
            "model": ["a", "a", "b", "b", "c", "c"],
            "condition": ["full", "probe"] * 3,
            "h_n": [1, 1, 2, 2, 3, 3],
            "operator_j": [1, 1, 2, 2, 3, 3],
            "measured_j": [2, 3, 5, 4, 6, 8],
        }
    )
    held_out = leave_model_out(frame)
    for row in held_out.itertuples():
        assert row.model not in row.calibration_models.split(";")
    changed = frame.copy()
    changed.loc[changed.model.eq("a"), "measured_j"] += 100
    new = leave_model_out(changed)
    np.testing.assert_array_equal(
        held_out[held_out.model.eq("a")].predicted_j, new[new.model.eq("a")].predicted_j
    )


def test_duplicate_configurations_never_cross_selection_folds():
    x = np.array([[1, 2, 0], [2, 3, 0], [1, 2, 0], [3, 4, 0], [2, 3, 0]])
    labels = grouped_folds(x, 3)
    assert labels[0] == labels[2]
    assert labels[1] == labels[4]


def test_constant_fit_is_positive_and_unit_consistent():
    x = np.array([[1, 2, 0], [2, 3, 0], [3, 4, 0]])
    fitted = fit_model(x, [2, 2, 2], [10, 10, 10], "constant")
    time, power, energy = predict(fitted, x)
    assert np.all(time > 0) and np.all(power > 0)
    np.testing.assert_allclose(energy, time * power * 1e-3)
    np.testing.assert_allclose(energy, 0.02)


def test_independent_table_and_graph_sum_agree():
    from llm_energy.api import predict_records

    records = load_records(discover_graphs(DATA / "graphs")[:1])
    table = estimate_table(extract_operators(records))
    prediction = predict_records(records, operators_only=True)
    for row in prediction["conditions"]:
        assert table.loc[
            table.condition.eq(row["condition"]), "total_j"
        ].sum() == pytest.approx(row["initial_j"], abs=1e-12)
    assert table.prediction_role.str.contains("without_structure").all()


def test_reference_set_must_match_graph_conditions(tmp_path):
    records = load_records(discover_graphs(DATA / "graphs")[:1])
    frame = pd.read_csv(DATA / "expected_predictions.csv").iloc[:1]
    reference = tmp_path / "references.csv"
    frame.to_csv(reference, index=False)
    with pytest.raises(ValueError, match="condition mismatch"):
        matched_conditions(records, reference)
