"""Pure conversions keep raw windows and per-forward dynamic references separate."""

import math


def forward_reference(counter_delta_j, idle_power_w, wall_s, event_s, repeats):
    values = [counter_delta_j, idle_power_w, wall_s, event_s]
    if (
        not all(math.isfinite(x) for x in values)
        or min(values) < 0
        or wall_s <= 0
        or event_s <= 0
    ):
        raise ValueError("Invalid counter/event/wall-time window")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats <= 0:
        raise ValueError("Repeated forwards must be a positive integer")
    dynamic = counter_delta_j - idle_power_w * wall_s
    return {
        "counter_delta_j": counter_delta_j,
        "idle_power_w": idle_power_w,
        "wall_s": wall_s,
        "event_s": event_s,
        "repeats": repeats,
        "dynamic_window_j": dynamic,
        "event_wall_ratio": min(event_s / wall_s, 1.0),
        "adjusted_per_forward_j": dynamic * min(event_s / wall_s, 1.0) / repeats,
        "conversion": "idle-subtracted counter window, event/wall ratio, divided by repeats",
        "clipped": False,
    }


def operator_reference(latency_ms, power_w, baseline_w, window_s, iterations):
    if not all(math.isfinite(x) for x in [latency_ms, power_w, baseline_w, window_s]):
        raise ValueError("Nonfinite operator measurement")
    if (
        latency_ms <= 0
        or window_s <= 0
        or iterations <= 0
        or min(power_w, baseline_w) < 0
    ):
        raise ValueError("Invalid operator measurement")
    signed = power_w - baseline_w
    # Preserve the archived acquisition convention, but expose clipping explicitly.
    net = max(signed, 0.0)
    return {
        "time_per_iter_ms": latency_ms,
        "power_mean_w": power_w,
        "baseline_power_w": baseline_w,
        "signed_net_power_w": signed,
        "net_power_w": net,
        "net_power_clipped": signed < 0,
        "window_s": window_s,
        "iterations": iterations,
        "gross_window_j": power_w * window_s,
        "net_window_j": net * window_s,
        "per_call_energy_tp_j": latency_ms * net * 1e-3,
        "per_call_energy_window_j": net * window_s / iterations,
    }
