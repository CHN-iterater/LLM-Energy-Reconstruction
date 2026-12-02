"""Independent calls and guarded execution groups, without fixed discounts."""

from collections import Counter, defaultdict
import math
import numpy as np
from llm_energy.modeling.functions import predict
from .mapping import call_configuration, prod

RULES = {"view", "weight_transpose", "gemm_merge"}


def reconstruct_stage(
    nodes,
    models,
    coefficient=0.0,
    execution_corrections=True,
    enabled_rules=None,
    strict_guards=True,
    configuration_mapper=None,
    execution_semantics=None,
):
    mapper = configuration_mapper or call_configuration
    semantics = execution_semantics or {}
    enabled = RULES if enabled_rules is None else set(enabled_rules)
    if enabled - RULES:
        raise ValueError(f"Unknown rule switches {enabled-RULES}")
    idx = {n["op_id"]: n for n in nodes}
    if len(idx) != len(nodes):
        raise ValueError("Duplicate call ids within stage")
    weight = {}
    overrides = {}
    group_members = {}
    rule = {}
    configs = {}
    initial = {}
    cache = {}
    traces = []
    rejected = Counter()
    for n in nodes:
        key, dims, info = mapper(n)
        if key not in models:
            raise ValueError(f'Uncalibrated operator {key} at {n["op_id"]}')
        configs[n["op_id"]] = (key, dims, info)
        ck = (key, dims)
        if ck not in cache:
            cache[ck] = float(predict(models[key], np.asarray([dims], float))[2][0])
        initial[n["op_id"]] = cache[ck]

    def exclusive(chain):
        ids = {n["op_id"] for n in chain}
        return all(
            not ({c for c in n.get("children", []) if c in idx} - ids)
            for n in chain[:-1]
        )

    def trace(name, chain):
        traces.append(
            {
                "rule": name,
                "members": [n["op_id"] for n in chain],
                "external_intermediate_users": not exclusive(chain),
            }
        )

    if execution_corrections:
        for n in nodes:
            semantic = semantics.get(n["op_id"])
            if semantic == "view":
                weight[n["op_id"]] = 0.0
                rule[n["op_id"]] = "evidenced_view"
                continue
            if semantic == "materialized_copy":
                continue
            if "view" in enabled and n["op_type"] in {
                "RESHAPE",
                "VIEW",
                "SLICE",
                "EXPAND",
            }:
                weight[n["op_id"]] = 0.0
                rule[n["op_id"]] = "view_candidate"
        for n in nodes:
            if "weight_transpose" not in enabled or n["op_type"] != "TRANSPOSE":
                continue
            if n["op_id"] in semantics:
                continue
            s = n["input_tensors"][0]["shape"]
            if (
                len(s) == 2
                and prod(s) > 200000
                and any(
                    c in idx and idx[c]["op_type"] in {"GEMM", "LINEAR", "BMM"}
                    for c in n.get("children", [])
                )
            ):
                weight[n["op_id"]] = 0.0
                rule[n["op_id"]] = "weight_transpose_candidate"
        candidates = defaultdict(list)
        for n in nodes:
            if "gemm_merge" in enabled and n["op_type"] == "GEMM":
                key, (rows, cols, k), info = configs[n["op_id"]]
                candidates[(tuple(sorted(n.get("parents", []))), rows, k)].append(n)
        for (_, rows, k), members in candidates.items():
            if len(members) < 2:
                continue
            trace("gemm_merge", members)
            if strict_guards:
                parents = members[0].get("parents", [])
                shapes = [n["input_tensors"][0]["shape"] for n in members]
                dtypes = [
                    n["input_tensors"][0].get("dtype", "unknown") for n in members
                ]
                valid = bool(parents) and all(
                    len(n["input_tensors"][0]["shape"]) >= 2
                    and len(n["input_tensors"][1]["shape"]) == 2
                    and configs[n["op_id"]][2].get("batch_count", 1) == 1
                    for n in members
                )
                valid = (
                    valid
                    and all(shape == shapes[0] for shape in shapes)
                    and len(set(dtypes)) == 1
                )
                names = [
                    (
                        n.get("metadata", {}).get("input_tensor_names", [None])[0]
                        if n.get("metadata", {}).get("input_tensor_names")
                        else n["input_tensors"][0].get("name")
                    )
                    for n in members
                ]
                if any(name is not None for name in names):
                    valid = (
                        valid
                        and all(name is not None for name in names)
                        and len(set(names)) == 1
                    )
                if not valid:
                    rejected["merge_missing_shared_parent_or_2d_compatibility"] += 1
                    continue
            representative = members[-1]["op_id"]
            total_cols = sum(configs[n["op_id"]][1][1] for n in members)
            overrides[representative] = (rows, total_cols, k)
            group_members[representative] = [n["op_id"] for n in members]
            for n in members[:-1]:
                weight[n["op_id"]] = 0.0
                rule[n["op_id"]] = "gemm_merge_member"
            rule[representative] = "gemm_merge_representative"
    calls = []
    ops = 0.0
    for n in nodes:
        nid = n["op_id"]
        key, dims, info = configs[nid]
        adjusted = overrides.get(nid, dims)
        w = weight.get(nid, 1.0)
        value = (
            initial[nid]
            if adjusted == dims
            else float(predict(models[key], np.asarray([adjusted], float))[2][0])
        )
        energy = w * value
        ops += energy
        ranges = models[key].get("calibration_range")
        outside = bool(
            ranges
            and any(
                d < lo or d > hi
                for d, lo, hi in zip(adjusted, ranges["min"], ranges["max"])
            )
        )
        calls.append(
            {
                "op_id": nid,
                "op_type": n["op_type"],
                "formula_key": key,
                "configuration": list(dims),
                "adjusted_configuration": list(adjusted),
                "weight": w,
                "initial_j": initial[nid],
                "energy_j": energy,
                "rule": rule.get(nid, "independent"),
                "outside_dimension_bounds": outside,
                "mapping": info,
            }
        )
    call_idx = {c["op_id"]: c for c in calls}
    groups = []
    used = set()
    for rep, members in group_members.items():
        groups.append(
            {
                "representative": rep,
                "members": members,
                "energy_j": sum(call_idx[x]["energy_j"] for x in members),
            }
        )
        used.update(members)
    for c in calls:
        if c["op_id"] not in used:
            groups.append(
                {
                    "representative": c["op_id"],
                    "members": [c["op_id"]],
                    "energy_j": c["energy_j"],
                }
            )
    assert math.isclose(
        sum(g["energy_j"] for g in groups), ops, rel_tol=1e-10, abs_tol=1e-12
    )
    widths = Counter(
        n["input_tensors"][1]["shape"][0]
        for n in nodes
        if n["op_type"] in {"GEMM", "LINEAR", "BMM"}
        and len(n.get("input_tensors", [])) >= 2
        and n["input_tensors"][1]["shape"]
    )
    h = widths.most_common(1)[0][0] if widths else 0
    hn = h * len(nodes)
    residual = coefficient * hn
    return {
        "initial_j": sum(initial.values()),
        "operator_j": ops,
        "residual_j": residual,
        "predicted_j": ops + residual,
        "h": h,
        "n_calls": len(nodes),
        "h_n": hn,
        "coefficient": coefficient,
        "proxy_calls": sum(c["mapping"]["proxy"] for c in calls),
        "outside_dimension_bounds": sum(c["outside_dimension_bounds"] for c in calls),
        "rule_counts": dict(Counter(rule.values())),
        "calls": calls,
        "groups": groups,
        "rule_traces": traces,
        "guard_rejections": dict(rejected),
    }
