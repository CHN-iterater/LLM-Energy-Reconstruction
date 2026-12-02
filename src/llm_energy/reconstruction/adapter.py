"""Adapt archived graphs and OperatorGraph JSON without importing its exporters."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from llm_energy.artifacts import read_json, sha256

CONDITIONS = {
    "prefill": "full_prompt_no_cache",
    "full_prompt": "full_prompt_no_cache",
    "decode": "single_token_probe_no_cache",
    "single_token_probe": "single_token_probe_no_cache",
    "full_prompt_no_cache": "full_prompt_no_cache",
    "single_token_probe_no_cache": "single_token_probe_no_cache",
}
RAW_TYPES = {
    "MatMul": "GEMM",
    "Gemm": "LINEAR",
    "Add": "ADD",
    "Sub": "SUB",
    "Mul": "MUL",
    "Div": "DIV",
    "Neg": "NEG",
    "Pow": "POW",
    "Sqrt": "SQRT",
    "Reciprocal": "RECIPROCAL",
    "Sigmoid": "SIGMOID",
    "IsNaN": "ISNAN",
    "Where": "WHERE",
    "Cast": "CAST",
    "Reshape": "RESHAPE",
    "Transpose": "TRANSPOSE",
    "Slice": "SLICE",
    "Concat": "CAT",
    "Expand": "EXPAND",
    "Gather": "EMBEDDING",
    "ReduceMean": "REDUCEMEAN",
    "ReduceSum": "REDUCESUM",
    "Softmax": "SOFTMAX",
    "LayerNormalization": "LAYER_NORM",
    "Erf": "ERF",
    "Tanh": "TANH",
    "Relu": "RELU",
}


@dataclass
class GraphRecord:
    model: str
    condition: str
    nodes: list[dict]
    source: dict
    execution: dict


def validate_nodes(nodes):
    if not nodes:
        raise ValueError("A graph condition must contain calls")
    index = {node["op_id"]: node for node in nodes}
    if len(index) != len(nodes):
        raise ValueError("Duplicate call IDs")
    for node in nodes:
        for direction, reverse in (("parents", "children"), ("children", "parents")):
            edges = node.get(direction, [])
            if len(edges) != len(set(edges)):
                raise ValueError(
                    "Call dependencies must be deduplicated; preserve operand multiplicity in metadata"
                )
            for edge in edges:
                if edge not in index or node["op_id"] not in index[edge].get(
                    reverse, []
                ):
                    raise ValueError(
                        f"Dangling or asymmetric dependency at {node['op_id']}"
                    )
        for tensor in node.get("input_tensors", []) + node.get("output_tensors", []):
            shape = tensor.get("shape")
            if shape is None or any(
                isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape
            ):
                raise ValueError(
                    f"Energy mapping requires known positive tensor extents at {node['op_id']}"
                )
    indegree = {key: len(node.get("parents", [])) for key, node in index.items()}
    queue = deque(key for key, degree in indegree.items() if degree == 0)
    visited = 0
    while queue:
        key = queue.popleft()
        visited += 1
        for child in index[key].get("children", []):
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if visited != len(index):
        raise ValueError("Cyclic call graph")


def adapt_graph(payload, condition=None, source=None):
    version = str(payload.get("schema_version", ""))
    if version not in {"1.0", "2.0"}:
        raise ValueError(f"Unsupported graph schema {version!r}")
    if condition is not None and condition not in CONDITIONS:
        raise ValueError("Unknown independent-forward condition")
    execution = deepcopy(payload.get("execution", {}))
    if (
        execution.get("use_cache") is True
        or execution.get("independent_forward") is False
    ):
        raise ValueError(
            "Cached or stateful generation is outside the calibrated forward protocol"
        )
    model = str(payload.get("model_name", "")).strip()
    if not model:
        raise ValueError("A model_name is required")
    groups = {}
    for original in payload.get("nodes", []):
        stage = original.get("stage")
        if (
            CONDITIONS.get(stage)
            and CONDITIONS.get(execution.get("condition"))
            and CONDITIONS[stage] != CONDITIONS[execution["condition"]]
        ):
            raise ValueError("Node stage conflicts with graph execution condition")
        declared = CONDITIONS.get(stage) or CONDITIONS.get(execution.get("condition"))
        requested = CONDITIONS.get(condition)
        if declared and requested and declared != requested:
            raise ValueError(
                "Explicit condition conflicts with graph execution metadata"
            )
        canonical = declared or requested
        if canonical is None:
            raise ValueError(
                f"Stage {stage!r} lacks a supported condition; specify --condition explicitly"
            )
        node = deepcopy(original)
        metadata = node.setdefault("metadata", {})
        raw = metadata.get("onnx_op_type") or node.get("raw_target")
        domain = metadata.get("domain", "")
        if domain not in {"", "ai.onnx"}:
            raise ValueError(f"Uncalibrated custom operator domain {domain!r}")
        if raw in {"MatMulInteger", "QLinearMatMul", "QGemm"}:
            raise ValueError(
                "Quantized matrix operations require their own calibration"
            )
        if version == "2.0":
            metadata["source_display_type"] = node.get("op_type")
            if raw:
                if raw not in RAW_TYPES:
                    raise ValueError(f"Uncalibrated raw operator {raw!r}")
                node["op_type"] = RAW_TYPES[raw]
            else:
                node["op_type"] = str(node["op_type"]).upper()
            if node["op_type"] in {"GEMM", "LINEAR", "BMM"}:
                operands = node.get("input_tensors", [])
                float_types = {"float16", "bfloat16", "float32", "float64"}
                if len(operands) < 2 or any(
                    t.get("dtype") not in float_types for t in operands[:2]
                ):
                    raise ValueError(
                        "Matrix energy functions require declared floating-point operands"
                    )
                if raw == "Gemm":
                    attributes = metadata.get("onnx_attributes", {})
                    if (
                        attributes.get("transA", 0) != 0
                        or attributes.get("alpha", 1) != 1
                        or attributes.get("beta", 1) != 1
                    ):
                        raise ValueError(
                            "Nonstandard Gemm attributes require a separately calibrated mapping"
                        )
                    if len(operands) == 2:
                        node["op_type"] = "GEMM"
                    elif len(operands) != 3 or len(operands[2].get("shape") or []) != 1:
                        raise ValueError(
                            "Gemm bias must match the calibrated vector-bias Linear recipe"
                        )
            if metadata.get("input_names"):
                if len(metadata["input_names"]) != len(node.get("input_tensors", [])):
                    raise ValueError(
                        "Ordered input names must align with input tensor records"
                    )
                metadata["input_tensor_names"] = list(metadata["input_names"])
        groups.setdefault(canonical, []).append(node)
    if not groups:
        raise ValueError("Graph has no calls")
    records = []
    for canonical, nodes in groups.items():
        validate_nodes(nodes)
        records.append(
            GraphRecord(
                model,
                canonical,
                nodes,
                source or {},
                {
                    **execution,
                    "condition": canonical,
                    "condition_source": (
                        "graph_metadata" if condition is None else "explicit_argument"
                    ),
                    "cache_evidence": (
                        "graph_metadata"
                        if "use_cache" in execution
                        else (
                            "legacy_archive_convention"
                            if version == "1.0"
                            else "declared_condition_only"
                        )
                    ),
                },
            )
        )
    return records


def load_records(paths, condition=None):
    result = []
    seen = set()
    for path in paths:
        path = Path(path)
        records = adapt_graph(
            read_json(path), condition, {"path": str(path), "sha256": sha256(path)}
        )
        for record in records:
            key = record.model.lower(), record.condition
            if key in seen:
                raise ValueError(f"Duplicate model/condition input {key}")
            seen.add(key)
            result.append(record)
    return result


def discover_graphs(folder):
    folder = Path(folder)
    if folder.is_file():
        return [folder]
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file()
        and (
            path.name in {"graph.json", "graph.json.gz"}
            or path.name.endswith(("_graph.json", "_graph.json.gz"))
        )
    )
