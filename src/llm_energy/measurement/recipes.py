"""Archive recipe semantics; importing this module does not import Torch."""

from .dependencies import require_torch

RECIPE_VERSION = "archive_recipes_v1"
COLD_CACHE = frozenset(
    {
        "SOFTMAX",
        "REDUCEMEAN",
        "EMBEDDING",
        "LAYER_NORM",
        "RESHAPE",
        "TRANSPOSE",
        "SLICE",
        "CAT",
        "EXPAND",
    }
)
SUPPORTED = frozenset(
    [
        "GEMM",
        "SOFTMAX",
        "REDUCEMEAN",
        "EMBEDDING",
        "ADD",
        "MUL",
        "NEG",
        "POW",
        "SQRT",
        "RECIPROCAL",
        "SIGMOID",
        "ISNAN",
        "WHERE",
        "CAST",
        "RESHAPE",
        "TRANSPOSE",
        "SLICE",
        "CAT",
        "EXPAND",
        "DIV",
        "ERF",
        "TANH",
        "LINEAR",
        "LAYER_NORM",
        "RELU",
    ]
)


def recipe(op_name, extra_params):
    torch = require_torch()
    F = torch.nn.functional

    def _op_gemm(a, b):
        return torch.matmul(a, b)

    def _op_softmax(x):
        return F.softmax(x, dim=-1)

    def _op_reducemean(x):
        return x.mean(dim=0, keepdim=True)

    def _op_embedding(weight, indices):
        if weight.shape[0] < weight.shape[1]:
            return weight[:, indices].contiguous()
        return F.embedding(indices, weight)

    def _op_add(a, b):
        return a + b

    def _op_mul(a, b):
        return a * b

    def _op_neg(a):
        return torch.neg(a)

    def _op_pow(a):
        return torch.pow(a, 2.0)

    def _op_sqrt(a):
        return torch.sqrt(a.abs() + 1e-8)

    def _op_reciprocal(a):
        return torch.reciprocal(a.abs() + 1e-8)

    def _op_sigmoid(a):
        return torch.sigmoid(a)

    def _op_isnan(a):
        return torch.isnan(a)

    def _op_where(cond, a, b):
        return torch.where(cond > 0, a, b)

    def _op_cast(a):
        return a.to(torch.float32).to(a.dtype)

    def _op_reshape(a, out_shape):
        return a.reshape(out_shape)

    def _op_transpose(a, out_shape):
        if len(a.shape) == 2 and out_shape == (a.shape[1], a.shape[0]):
            return a.t().contiguous()
        return a.reshape(out_shape).contiguous()

    def _op_slice(a, out_n):
        return a[:out_n, :]

    def _op_cat(a):
        return torch.cat([a, a], dim=0)

    def _op_expand(a, out_m):
        return a.expand(-1, out_m)

    def _op_div(a, b):
        return a / b

    def _op_erf(a):
        return torch.erf(a)

    def _op_tanh(a):
        return torch.tanh(a)

    def _op_linear(x, w, b):
        return F.linear(x, w, b)

    def _op_layer_norm(x, w, b, normalized_shape):
        return F.layer_norm(x, normalized_shape, weight=w, bias=b)

    def _op_relu(a):
        return torch.relu(a)

    OPERATOR_REGISTRY = {
        "GEMM": (_op_gemm, 2, False),
        "SOFTMAX": (_op_softmax, 1, False),
        "REDUCEMEAN": (_op_reducemean, 1, False),
        "EMBEDDING": (_op_embedding, 2, False),
        "ADD": (_op_add, 2, False),
        "MUL": (_op_mul, 2, False),
        "NEG": (_op_neg, 1, False),
        "POW": (_op_pow, 1, False),
        "SQRT": (_op_sqrt, 1, False),
        "RECIPROCAL": (_op_reciprocal, 1, False),
        "SIGMOID": (_op_sigmoid, 1, False),
        "ISNAN": (_op_isnan, 1, False),
        "WHERE": (_op_where, 3, False),
        "CAST": (_op_cast, 1, False),
        "RESHAPE": (_op_reshape, 1, True),
        "TRANSPOSE": (_op_transpose, 1, True),
        "SLICE": (_op_slice, 1, True),
        "CAT": (_op_cat, 1, False),
        "EXPAND": (_op_expand, 1, True),
        "DIV": (_op_div, 2, False),
        "ERF": (_op_erf, 1, False),
        "TANH": (_op_tanh, 1, False),
        "LINEAR": (_op_linear, 3, False),
        "LAYER_NORM": (_op_layer_norm, 3, True),
        "RELU": (_op_relu, 1, False),
    }

    if op_name not in OPERATOR_REGISTRY:
        return None
    func, _, needs_params = OPERATOR_REGISTRY[op_name]
    if not needs_params:
        return func
    if op_name == "RESHAPE":
        out_shape = extra_params.get("out_shape")
        return lambda a: func(a, out_shape)
    elif op_name == "TRANSPOSE":
        out_shape = extra_params.get("out_shape")
        return lambda a: func(a, out_shape)
    elif op_name == "SLICE":
        out_n = extra_params.get("out_n")
        return lambda a: func(a, out_n)
    elif op_name == "EXPAND":
        out_m = extra_params.get("out_m")
        return lambda a: func(a, out_m)
    elif op_name == "LAYER_NORM":
        norm_shape = extra_params.get("normalized_shape")
        return lambda x, w, b: func(x, w, b, norm_shape)
    return func
