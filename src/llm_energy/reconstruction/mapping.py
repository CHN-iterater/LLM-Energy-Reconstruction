"""Archive-compatible local dimensions; inactive K may remain zero."""

import math


def prod(shape):
    if any(not isinstance(d, (int, float)) or d <= 0 for d in shape):
        raise ValueError(f"Unknown or nonpositive tensor shape: {shape}")
    return math.prod(shape)


def call_configuration(node):
    kind = node["op_type"].upper()
    ins = [t["shape"] for t in node.get("input_tensors", [])]
    outs = [t["shape"] for t in node.get("output_tensors", [])]
    if not ins or not outs:
        raise ValueError(f'Missing tensors: {node["op_id"]}')
    for s in ins + outs:
        prod(s)
    info = {"proxy": False, "dtype": node["input_tensors"][0].get("dtype", "unknown")}
    aliases = {
        "SUB": "ADD",
        "MEAN": "REDUCEMEAN",
        "REDUCESUM": "REDUCEMEAN",
        "VIEW": "RESHAPE",
        "BMM": "GEMM",
    }
    key = aliases.get(kind, kind)
    if key != kind:
        info.update(proxy=True, proxy_of=key)
    if kind in {"GEMM", "LINEAR", "BMM"}:
        if len(ins) < 2 or len(ins[0]) < 2 or len(outs[0]) < 2:
            raise ValueError(f'Unsupported matrix call: {node["op_id"]}')
        # Output columns resolve [K,N] versus Linear's [N,K] layout.
        n = prod(outs[0][:-1])
        m = outs[0][-1]
        k = ins[0][-1]
        batch = prod(outs[0][:-2])
        info.update(
            batch_count=batch, weight_shape=ins[1], batch_policy="fold_output_rows"
        )
        if batch > 1:
            info.update(proxy=True, batch_proxy=True)
        return key, (n, m, k), info
    if kind in {"SOFTMAX", "LAYER_NORM"}:
        s = ins[0]
        return key, (prod(s[:-1]), s[-1], 0), info
    if key == "REDUCEMEAN":
        retained = prod(outs[0])
        size = prod(ins[0])
        if size % retained:
            raise ValueError("Reduction output does not divide input size")
        info.update(
            proxy=True,
            axis_layout_proxy=True,
            note="Microbenchmark reduces dimension zero; logical reduced/retained extents are mapped here.",
        )
        return key, (size // retained, retained, 0), info
    if kind == "EMBEDDING":
        if len(ins[0]) != 2:
            raise ValueError("Embedding table must be two-dimensional")
        info.update(
            proxy=True,
            index_count=prod(ins[1]),
            note="Index count is not a fitted feature; benchmark input recipe couples it to output_M.",
        )
        return key, (ins[0][0], ins[0][1], 0), info
    s = max(outs, key=prod)
    if len(s) < 2:
        return key, (prod(s), 1, 0), info
    return key, (prod(s[:-1]), s[-1], 0), info
