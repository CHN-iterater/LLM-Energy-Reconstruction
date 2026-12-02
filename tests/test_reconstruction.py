import json

import pytest

from llm_energy.api import predict_graph
from llm_energy.artifacts import DATA, read_json, validate_calibration
from llm_energy.reconstruction.adapter import adapt_graph, load_records
from llm_energy.verification import verify_paper


def node(key, kind, shape=(2, 3), parents=(), children=(), inputs=None):
    return {
        "op_id": key,
        "op_type": kind,
        "stage": "full_prompt",
        "parents": list(parents),
        "children": list(children),
        "input_tensors": inputs or [{"shape": list(shape), "dtype": "float32"}],
        "output_tensors": [{"shape": list(shape), "dtype": "float32"}],
        "metadata": {},
    }


def graph(nodes):
    return {
        "schema_version": "2.0",
        "model_name": "test-model",
        "nodes": nodes,
        "execution": {
            "condition": "full_prompt",
            "use_cache": False,
            "independent_forward": True,
        },
    }


def predict(nodes):
    return predict_graph(graph(nodes), operators_only=True)["conditions"][0]


def test_complete_paper_replay():
    result = verify_paper()
    assert result["conditions"] == result["window_references_verified"] == 14
    assert result["graph_calls"] == 26074
    assert result["held_out_mae_j"] == pytest.approx(0.11782755363587427, abs=1e-12)


def test_general_view_keeps_energy_without_evidence():
    transform = node("view", "RESHAPE")
    assert predict([transform])["operator_j"] > 0
    transform["metadata"]["energy_semantics"] = {
        "confirmed": True,
        "source": "runtime_tensor_metadata",
        "kind": "view",
    }
    # A graph made exclusively of evidenced zero-energy views is rejected by the
    # public API as a nonpositive total; the aggregator itself preserves zero.
    from llm_energy.artifacts import load_registry
    from llm_energy.reconstruction.aggregation import aggregate

    _, registry = load_registry()
    assert aggregate([transform], registry["models"])["operator_j"] == 0
    transform["metadata"]["energy_semantics"]["kind"] = "materialized_copy"
    with pytest.raises(ValueError, match="calibrated copy"):
        predict([transform])


def projections(shared=True, with_bias=False):
    root = node("root", "ADD", children=["m1", "m2"])
    nodes = [root]
    for name, width, input_name in [("m1", 4, "a"), ("m2", 5, "a" if shared else "b")]:
        matrix = node(
            name,
            "GEMM",
            shape=(2, width),
            parents=["root"],
            children=[name + "bias"] if with_bias else [],
            inputs=[
                {"shape": [2, 3], "dtype": "float32"},
                {"shape": [3, width], "dtype": "float32"},
            ],
        )
        matrix["raw_target"] = "MatMul"
        matrix["metadata"] = {
            "onnx_op_type": "MatMul",
            "input_names": [input_name, name + "weight"],
        }
        nodes.append(matrix)
        if with_bias:
            bias = node(
                name + "bias",
                "ADD",
                shape=(2, width),
                parents=[name],
                inputs=[
                    {"shape": [2, width], "dtype": "float32"},
                    {"shape": [width], "dtype": "float32"},
                ],
            )
            nodes.append(bias)
    return nodes


def test_ordered_input_names_guard_projection_groups():
    yes, no = predict(projections()), predict(projections(shared=False))
    assert yes["group_counts"].get("shared_input_projection", 0) == 1
    assert no["group_counts"].get("shared_input_projection", 0) == 0
    assert (
        no["guard_rejections"]["merge_missing_shared_parent_or_2d_compatibility"] == 1
    )


def test_complete_linear_has_priority_and_groups_partition_calls():
    result = predict(projections(with_bias=True))
    assert result["linear_recovered_pairs"] == 2
    assert result["cancelled_projection_merges"] == 1
    members = [m for group in result["groups"] for m in group["members"]]
    assert len(members) == len(set(members)) == 5
    assert sum(group["energy_j"] for group in result["groups"]) == pytest.approx(
        result["operator_j"]
    )


def test_raw_onnx_type_overrides_presentation_alias():
    call = node("cast", "GEMM")
    call["metadata"] = {"onnx_op_type": "Cast", "domain": ""}
    assert predict([call])["calls"][0]["formula_key"] == "CAST"


@pytest.mark.parametrize("shape", [None, [-1, 3], [0, 3], [True, 3], [2.0, 3]])
def test_unknown_or_invalid_shape_is_not_zero_energy(shape):
    call = node("unknown", "ADD")
    call["input_tensors"][0]["shape"] = shape
    with pytest.raises(ValueError, match="known positive"):
        adapt_graph(graph([call]))


@pytest.mark.parametrize(
    "metadata",
    [
        {"domain": "custom", "onnx_op_type": "Add"},
        {"onnx_op_type": "MatMulInteger"},
        {"onnx_op_type": "Attention"},
    ],
)
def test_uncalibrated_raw_operators_are_rejected(metadata):
    call = node("unsupported", "ADD")
    call["metadata"] = metadata
    with pytest.raises(ValueError, match="[Uu]ncalibrated|Quantized"):
        adapt_graph(graph([call]))


def test_cached_generation_is_rejected():
    payload = graph([node("x", "ADD")])
    payload["execution"]["use_cache"] = True
    with pytest.raises(ValueError, match="Cached"):
        adapt_graph(payload)


def test_conflicting_stage_and_execution_are_rejected():
    payload = graph([node("x", "ADD")])
    payload["execution"]["condition"] = "single_token_probe"
    with pytest.raises(ValueError, match="Node stage conflicts"):
        adapt_graph(payload)


def test_integer_matmul_cannot_use_float_calibration():
    calls = projections()
    calls[1]["input_tensors"][0]["dtype"] = "int64"
    with pytest.raises(ValueError, match="floating-point"):
        adapt_graph(graph(calls))


def test_generic_forward_requires_an_explicit_condition():
    payload = graph([node("x", "ADD")])
    payload["execution"] = {}
    payload["nodes"][0]["stage"] = "forward"
    with pytest.raises(ValueError, match="specify --condition"):
        adapt_graph(payload)
    record = adapt_graph(payload, "single_token_probe_no_cache")[0]
    assert record.condition == "single_token_probe_no_cache"
    assert record.execution["cache_evidence"] == "declared_condition_only"


def test_duplicate_or_broken_dependencies_are_rejected():
    payload = graph([node("x", "ADD", children=["missing"])])
    with pytest.raises(ValueError, match="Dangling"):
        adapt_graph(payload)
    payload = graph(
        [
            node("x", "ADD", parents=["y"], children=["y"]),
            node("y", "ADD", parents=["x"], children=["x"]),
        ]
    )
    with pytest.raises(ValueError, match="Cyclic"):
        adapt_graph(payload)


def test_calibration_rejects_registry_or_kernel_changes(tmp_path, monkeypatch):
    calibration = read_json(DATA / "calibration.json")
    registry = tmp_path / "models.json"
    registry.write_text(
        json.dumps(read_json(DATA / "models_selected.json")), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="registry mismatch"):
        validate_calibration(calibration, registry)
    monkeypatch.setattr(
        "llm_energy.artifacts.implementation_signature", lambda: "changed"
    )
    with pytest.raises(ValueError, match="implementation mismatch"):
        validate_calibration(calibration, DATA / "models_selected.json")


def test_custom_registry_requires_explicit_prediction_role():
    with pytest.raises(ValueError, match="custom registry"):
        predict_graph(graph([node("x", "ADD")]), DATA / "models_selected.json")


def test_model_condition_inputs_cannot_be_overwritten(tmp_path):
    payload = graph([node("x", "ADD")])
    a, b = tmp_path / "full_prompt_graph.json", tmp_path / "other_graph.json"
    for path in [a, b]:
        path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate model/condition"):
        load_records([a, b])
