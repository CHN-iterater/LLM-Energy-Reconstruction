"""Guarded aggregation with explicit benchmark semantics and separate recognition."""

import hashlib
import json
import math
from collections import Counter
from .mapping import call_configuration
from .groups import reconstruct_stage
from .patterns import recoverable_linear_pairs, recognize_semantic_units
from llm_energy.modeling.functions import predict
import numpy as np


PROFILE = "semantic_evidence_v5"


def profile_spec(profile=PROFILE):
    if profile != PROFILE:
        raise ValueError(
            f"Unsupported profile {profile}; production supports {PROFILE}"
        )
    return {
        "schema": "aggregation_v5",
        "name": profile,
        "strict_guards": True,
        "cat_input_fix": True,
        "rms_discount": False,
        "linear_recovery": "same-dtype MatMul plus parameter-vector bias; one matrix user; whole calibrated Linear",
        "general_view_candidates": False,
        "fixed_fractional_discounts": False,
        "priority": "Linear recovery overrides overlapping projection packing",
        "structure_recognition": "normalization, gated activation, masked attention and RoPE; no uncalibrated replacement",
        "execution_evidence": "confirmed runtime_tensor_metadata or kernel_trace overrides view/copy candidates",
        "projection_packing": "guarded algebraic approximation, not runtime fusion evidence",
    }


def profile_signature(profile):
    return hashlib.sha256(
        json.dumps(profile_spec(profile), sort_keys=True).encode("utf-8")
    ).hexdigest()


def map_configuration(node, cat_input_fix=True):
    key, dims, info = call_configuration(node)
    info = {
        **info,
        "mapping_schema": (
            "microbenchmark_nmk_v3" if cat_input_fix else "microbenchmark_nmk_v2"
        ),
    }
    if node["op_type"] == "CAT" and cat_input_fix:
        inputs = node["input_tensors"]
        out = node["output_tensors"][0]["shape"]
        compatible = (
            len(inputs) == 2
            and bool(inputs[0]["shape"])
            and inputs[0]["shape"] == inputs[1]["shape"]
        )
        compatible = compatible and inputs[0].get("dtype") == inputs[1].get("dtype")
        compatible = compatible and math.prod(out) == 2 * math.prod(inputs[0]["shape"])
        info["cat_benchmark_equivalent"] = bool(compatible)
        if compatible:
            shape = inputs[0]["shape"]
            dims = (
                math.prod(shape[:-1]) if len(shape) > 1 else shape[0],
                shape[-1] if len(shape) > 1 else 1,
                0,
            )
            info.update(
                cat_size_source="one input of measured cat([a,a]) recipe",
                cat_axis_layout_unverified=True,
                proxy=True,
            )
        else:
            info.update(
                cat_size_source="legacy output-size proxy; unequal input recipe uncalibrated",
                proxy=True,
            )
    warnings = {
        "SQRT": "benchmark includes abs and epsilon addition; no bare-sqrt calibration",
        "RECIPROCAL": "benchmark includes abs and epsilon addition; no bare-reciprocal calibration",
        "CAST": "benchmark round-trip cast differs from a single graph Cast",
        "TRANSPOSE": "benchmark materializes contiguous output; view/copy evidence required",
        "EMBEDDING": "index count is not an independently calibrated feature",
    }
    if key in warnings:
        info["benchmark_semantics_warning"] = warnings[key]
    semantic = node.get("metadata", {}).get("energy_semantics", {})
    if semantic.get("confirmed"):
        if semantic.get("source") not in {"runtime_tensor_metadata", "kernel_trace"}:
            raise ValueError(
                "Execution semantics require runtime_tensor_metadata or kernel_trace evidence"
            )
        if semantic.get("kind") == "materialized_copy" and key in {
            "RESHAPE",
            "SLICE",
            "EXPAND",
        }:
            raise ValueError(
                f"Materialized {key} needs its own calibrated copy function, not a view constant"
            )
    return key, dims, info


def apply_linear_recovery(nodes, models, result):
    pairs = recoverable_linear_pairs(nodes)
    if pairs and "LINEAR" not in models:
        raise ValueError(
            "Complete bias Linear recovery requires its calibrated LINEAR function"
        )
    matrices = {m for m, _ in pairs}
    biases = {b for _, b in pairs}
    calls = {c["op_id"]: c for c in result["calls"]}
    groups = []
    cancelled = 0
    for group in result["groups"]:
        members = group["members"]
        if set(members) & matrices:
            if len(members) > 1:
                cancelled += 1
            for mid in members:
                if mid in matrices:
                    continue
                c = calls[mid]
                c.update(
                    weight=1.0,
                    energy_j=c["initial_j"],
                    adjusted_configuration=c["configuration"][:],
                    rule="independent",
                )
                groups.append(
                    {"representative": mid, "members": [mid], "energy_j": c["energy_j"]}
                )
        elif not (set(members) & biases):
            groups.append(group)
    for matrix, bias in pairs:
        c = calls[matrix]
        dims = c["configuration"]
        energy = float(predict(models["LINEAR"], np.array([dims], float))[2][0])
        c.update(
            weight=1.0,
            energy_j=energy,
            adjusted_configuration=dims[:],
            rule="linear_recovery_representative",
            group_formula_key="LINEAR",
            group_configuration=dims[:],
            energy_assignment="complete group energy assigned to representative; initial_j remains original independent call",
        )
        calls[bias].update(
            weight=0.0,
            energy_j=0.0,
            rule="linear_recovery_member",
            energy_assignment="included in complete Linear group, not a free standalone Add",
        )
        groups.append(
            {
                "representative": matrix,
                "members": [matrix, bias],
                "energy_j": energy,
                "kind": "complete_linear",
                "formula_key": "LINEAR",
                "configuration": dims[:],
            }
        )
        result["rule_traces"].append(
            {
                "rule": "complete_linear",
                "members": [matrix, bias],
                "status": "applied measured-function recovery",
                "external_intermediate_users": False,
            }
        )
    for group in groups:
        representative = group["representative"]
        c = calls[representative]
        group.setdefault(
            "kind",
            "shared_input_projection" if len(group["members"]) > 1 else c["rule"],
        )
        group.setdefault("formula_key", c["formula_key"])
        group.setdefault("configuration", c["adjusted_configuration"][:])
        group["group_id"] = "group:" + representative
        for mid in group["members"]:
            calls[mid]["energy_group"] = group["group_id"]
    for trace in result["rule_traces"]:
        if trace["rule"] == "gemm_merge" and set(trace["members"]) & matrices:
            trace["status"] = "cancelled_by_complete_linear_recovery"
    result.update(
        groups=groups,
        operator_j=sum(g["energy_j"] for g in groups),
        linear_recovered_pairs=len(pairs),
        cancelled_projection_merges=cancelled,
        rule_counts=dict(Counter(c["rule"] for c in result["calls"])),
        group_counts=dict(Counter(g["kind"] for g in groups)),
    )
    result["predicted_j"] = result["operator_j"] + result["residual_j"]
    assert math.isclose(
        sum(c["energy_j"] for c in result["calls"]),
        result["operator_j"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    return result


def aggregate(nodes, models, profile="semantic_evidence_v5"):
    spec = profile_spec(profile)
    semantics = {}
    if profile != "legacy_v2":
        for node in nodes:
            evidence = node.get("metadata", {}).get("energy_semantics", {})
            if evidence.get("confirmed"):
                if evidence.get("kind") not in {"view", "materialized_copy"}:
                    raise ValueError("Unknown execution semantics kind")
                if node["op_type"] not in {
                    "TRANSPOSE",
                    "RESHAPE",
                    "VIEW",
                    "SLICE",
                    "EXPAND",
                }:
                    raise ValueError(
                        "View/copy evidence must describe a data transform"
                    )
                semantics[node["op_id"]] = evidence["kind"]
    enabled = {"weight_transpose", "gemm_merge"}
    result = reconstruct_stage(
        nodes,
        models,
        enabled_rules=enabled,
        strict_guards=spec["strict_guards"],
        configuration_mapper=lambda node: map_configuration(
            node, spec["cat_input_fix"]
        ),
        execution_semantics=semantics,
    )
    result = apply_linear_recovery(nodes, models, result)
    structures = recognize_semantic_units(nodes)
    result.update(
        aggregation_profile=profile,
        aggregation_signature=profile_signature(profile),
        structures=structures,
        structure_counts=dict(Counter(s["kind"] for s in structures)),
        benchmark_semantics_counts=dict(
            Counter(
                c["formula_key"]
                for c in result["calls"]
                if "benchmark_semantics_warning" in c["mapping"]
            )
        ),
        cat_size_corrected_calls=sum(
            c["mapping"].get("cat_benchmark_equivalent", False) for c in result["calls"]
        ),
    )
    used = [member for group in result["groups"] for member in group["members"]]
    if len(used) != len(set(used)) or set(used) != {n["op_id"] for n in nodes}:
        raise ValueError("Energy groups must partition calls exactly once")
    return result
