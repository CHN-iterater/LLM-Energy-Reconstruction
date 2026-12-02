"""Versioned input construction for archive-compatible recipes."""

from .dependencies import require_torch


def build_inputs(test_case, device, dtype):
    torch = require_torch()
    op_name = test_case["operator"]
    n, m, k = (test_case["in_n"], test_case["in_m"], test_case["in_k"])
    out_n, out_m = (test_case["out_n"], test_case["out_m"])
    inputs = []
    extra_params = {}
    if op_name == "GEMM":
        a = torch.randn(max(n, 1), max(k, 1), device=device, dtype=dtype)
        b = torch.randn(max(k, 1), max(m, 1), device=device, dtype=dtype)
        inputs = [a, b]
    elif op_name in ("ADD", "MUL"):
        a = torch.randn(max(n, 1), max(m, 1), device=device, dtype=dtype)
        b = torch.randn(max(n, 1), max(m, 1), device=device, dtype=dtype)
        inputs = [a, b]
    elif op_name == "WHERE":
        cond = torch.randint(0, 2, (max(n, 1), max(m, 1)), device=device, dtype=dtype)
        a = torch.randn(max(n, 1), max(m, 1), device=device, dtype=dtype)
        b = torch.randn(max(n, 1), max(m, 1), device=device, dtype=dtype)
        inputs = [cond, a, b]
    elif op_name in (
        "NEG",
        "POW",
        "SQRT",
        "RECIPROCAL",
        "SIGMOID",
        "ISNAN",
        "CAST",
        "SOFTMAX",
        "RELU",
    ):
        a = torch.randn(max(n, 1), max(m, 1), device=device, dtype=dtype)
        inputs = [a]
    elif op_name == "REDUCEMEAN":
        a = torch.randn(max(n, 1), max(m, 1), device=device, dtype=dtype)
        inputs = [a]
    elif op_name == "RESHAPE":
        total_in = max(n, 1) * max(m, 1)
        total_out = max(out_n, 1) * max(out_m, 1)
        if total_out != total_in:
            out_n_adj = max(n, 1)
            out_m_adj = max(m, 1)
        else:
            out_n_adj, out_m_adj = (max(out_n, 1), max(out_m, 1))
        a = torch.randn(max(n, 1), max(m, 1), device=device, dtype=dtype)
        inputs = [a]
        extra_params["out_shape"] = (out_n_adj, out_m_adj)
    elif op_name == "TRANSPOSE":
        a = torch.randn(max(n, 1), max(m, 1), device=device, dtype=dtype)
        inputs = [a]
        total_in = max(n, 1) * max(m, 1)
        total_out = max(out_n, 1) * max(out_m, 1)
        if total_out == total_in and total_out > 0:
            extra_params["out_shape"] = (max(out_n, 1), max(out_m, 1))
        else:
            extra_params["out_shape"] = (max(m, 1), max(n, 1))
    elif op_name == "SLICE":
        a = torch.randn(max(n, 1), max(m, 1), device=device, dtype=dtype)
        inputs = [a]
        desired_out_n = max(out_n, 1) if out_n > 0 else max(n // 2, 1)
        extra_params["out_n"] = min(desired_out_n, max(n, 1))
    elif op_name == "CAT":
        a = torch.randn(max(n, 1), max(m, 1), device=device, dtype=dtype)
        inputs = [a]
    elif op_name == "EXPAND":
        a = torch.randn(max(n, 1), 1, device=device, dtype=dtype)
        inputs = [a]
        extra_params["out_m"] = max(out_m, 1) if out_m > 0 else max(1, 1)
    elif op_name == "EMBEDDING":
        weight = torch.randn(max(n, 1), max(m, 1), device=device, dtype=dtype)
        vocab_size = weight.shape[0]
        num_indices = max(out_m, 1) if out_m > 0 else 1
        indices = torch.randint(
            0, vocab_size, (num_indices,), device=device, dtype=torch.long
        )
        inputs = [weight, indices]
    elif op_name == "DIV":
        a = torch.randn(max(n, 1), max(m, 1), device=device, dtype=dtype)
        b = torch.randn(max(n, 1), max(m, 1), device=device, dtype=dtype)
        inputs = [a, b]
    elif op_name in ("ERF", "TANH"):
        a = torch.randn(max(n, 1), max(m, 1), device=device, dtype=dtype)
        inputs = [a]
    elif op_name == "LINEAR":
        in_features = max(k, 1)
        out_features = max(m, 1)
        x = torch.randn(max(n, 1), in_features, device=device, dtype=dtype)
        w = torch.randn(out_features, in_features, device=device, dtype=dtype)
        b = torch.randn(out_features, device=device, dtype=dtype)
        inputs = [x, w, b]
    elif op_name == "LAYER_NORM":
        x = torch.randn(max(n, 1), max(m, 1), device=device, dtype=dtype)
        w = torch.randn(max(m, 1), device=device, dtype=dtype)
        b = torch.randn(max(m, 1), device=device, dtype=dtype)
        inputs = [x, w, b]
        extra_params["normalized_shape"] = (max(m, 1),)
    else:
        a = torch.randn(max(n, 1), max(m, 1), device=device, dtype=dtype)
        inputs = [a]
    return (inputs, extra_params)
