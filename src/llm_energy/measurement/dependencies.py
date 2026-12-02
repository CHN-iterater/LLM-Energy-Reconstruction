"""Optional hardware dependencies are loaded only for requested acquisition."""


def require_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "GPU measurement requires installation with [measure]"
        ) from exc
    return torch


def require_cuda(device=0):
    torch = require_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no measurement was performed")
    if device < 0 or device >= torch.cuda.device_count():
        raise ValueError("Invalid CUDA device index")
    torch.cuda.set_device(device)
    return torch
