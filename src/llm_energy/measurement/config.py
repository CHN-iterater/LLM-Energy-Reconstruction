"""Explicit acquisition protocols; these are new runs, not archived measurements."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class OperatorConfig:
    device: int = 0
    nvml_device: int | None = None
    dtype: str = "float16"
    repeats: int = 3
    measure_ms: int = 10000
    warmup_ms: int = 2000
    sampling_ms: int = 1000
    cooldown_ms: int = 5000
    stabilization_ms: int = 1000
    idle_seconds: float = 10.0
    keepalive_ms: int = 50
    cold_iterations: int = 10
    cold_cache: str = "auto"
    seed: int = 20261118
    protocol: str = "operator_power_windows_v1"

    def __post_init__(self):
        if self.dtype not in {
            "float16",
            "bfloat16",
            "float32",
        } or self.cold_cache not in {"auto", "force"}:
            raise ValueError("Unsupported operator dtype or cache policy")
        if (
            type(self.device) is not int
            or self.device < 0
            or (
                self.nvml_device is not None
                and (type(self.nvml_device) is not int or self.nvml_device < 0)
            )
        ):
            raise ValueError("Device indices must be nonnegative")
        for name in [
            "repeats",
            "measure_ms",
            "sampling_ms",
            "keepalive_ms",
            "cold_iterations",
        ]:
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if (
            min(self.warmup_ms, self.cooldown_ms, self.stabilization_ms) < 0
            or not math.isfinite(self.idle_seconds)
            or self.idle_seconds <= 0
        ):
            raise ValueError("Invalid warmup, cooldown or idle interval")


@dataclass(frozen=True)
class ForwardConfig:
    device: int = 0
    nvml_device: int | None = None
    repeats: int = 100
    windows: int = 1
    idle_seconds: float = 10.0
    warmup_seconds: float = 2.0
    cooldown_seconds: float = 30.0
    input_interface: str = "input_ids_only"
    protocol: str = "independent_forward_counter_v1"

    def __post_init__(self):
        if (
            type(self.device) is not int
            or self.device < 0
            or (self.nvml_device is not None and self.nvml_device < 0)
            or type(self.repeats) is not int
            or type(self.windows) is not int
            or self.repeats <= 0
            or self.windows <= 0
        ):
            raise ValueError("Invalid device, repeats or windows")
        if self.input_interface not in {
            "input_ids_only",
            "input_ids_and_attention_mask",
        }:
            raise ValueError("Unsupported input interface")
        if not all(
            math.isfinite(v)
            for v in [self.idle_seconds, self.warmup_seconds, self.cooldown_seconds]
        ):
            raise ValueError("Nonfinite measurement interval")
        if (
            self.idle_seconds <= 0
            or min(self.warmup_seconds, self.cooldown_seconds) < 0
        ):
            raise ValueError("Invalid idle, warmup or cooldown interval")
