from types import SimpleNamespace

import pytest

from llm_energy.measurement.config import ForwardConfig, OperatorConfig
from llm_energy.measurement.conversion import forward_reference, operator_reference
from llm_energy.measurement.operators import OperatorRunner, load_cases


def test_reference_keeps_window_and_single_pass_quantities_distinct():
    row = forward_reference(100, 10, 2, 1, 100)
    assert row["dynamic_window_j"] == 80
    assert row["adjusted_per_forward_j"] == 0.4
    assert row["clipped"] is False
    assert forward_reference(1, 10, 2, 1, 100)["adjusted_per_forward_j"] < 0


def test_operator_conversion_records_clipping_and_two_energy_definitions():
    row = operator_reference(2, 20, 10, 5, 100)
    assert row["net_window_j"] == 50
    assert row["per_call_energy_tp_j"] == 0.02
    assert row["per_call_energy_window_j"] == 0.5
    assert operator_reference(2, 5, 10, 5, 100)["net_power_clipped"]


@pytest.mark.parametrize("repeats", [0, -1, 2.5, True])
def test_invalid_repeats_do_not_produce_energy(repeats):
    with pytest.raises(ValueError):
        forward_reference(100, 10, 2, 1, repeats)


def test_configurations_reject_invalid_intervals():
    with pytest.raises(ValueError):
        OperatorConfig(sampling_ms=0)
    with pytest.raises(ValueError):
        ForwardConfig(idle_seconds=float("nan"))


def test_benchmark_cases_accept_old_columns_without_silent_integer_rounding(tmp_path):
    path = tmp_path / "operators.csv"
    path.write_text(
        "算子名,输入N,输入M,输入K\nADD,2,3,0\nADD,2,3,0\n", encoding="utf-8"
    )
    assert len(load_cases(path)) == 1
    path.write_text("operator,in_n,in_m,in_k\nADD,2.5,3,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dimension"):
        load_cases(path)


def test_cold_path_performs_complete_requested_repetitions(monkeypatch):
    # A fake CUDA backend verifies the historical repeat-count bug without
    # claiming to validate hardware timing or power accuracy.
    runner = OperatorRunner.__new__(OperatorRunner)
    runner.config = OperatorConfig(
        repeats=3, cold_iterations=2, warmup_ms=0, stabilization_ms=0
    )

    def event(**kwargs):
        return SimpleNamespace(record=lambda: None, elapsed_time=lambda end: 2)

    runner.torch = SimpleNamespace(
        is_floating_point=lambda tensor: True,
        randn_like=lambda tensor: tensor,
        cuda=SimpleNamespace(Event=event),
    )
    runner.flush = lambda: None
    runner.sync = lambda: None
    calls = []

    def power_window(operation):
        for i in range(2):
            operation(i)
        return 2, 1.0, 20.0, [{"power_w": 20.0}]

    runner._power_window = power_window
    monkeypatch.setattr(
        "llm_energy.measurement.operators.time.sleep", lambda seconds: None
    )
    result = runner.cold(lambda *inputs: calls.append(1), [object()])
    assert [row["repeat"] for row in result] == [0, 1, 2]
    assert all(len(row["latencies_ms"]) == 2 for row in result)
    assert len(calls) == 12


def test_missing_gpu_does_not_create_zero_measurement(monkeypatch):
    import llm_energy.measurement.dependencies as dependencies

    monkeypatch.setattr(
        dependencies,
        "require_torch",
        lambda: SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    with pytest.raises(RuntimeError, match="no measurement"):
        dependencies.require_cuda()
