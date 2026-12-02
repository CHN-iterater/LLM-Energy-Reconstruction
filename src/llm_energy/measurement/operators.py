"""Operator acquisition with explicit repetitions, raw samples and baseline scopes."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from threading import Event, Thread
import csv
import time

from llm_energy.artifacts import sha256, write_json
from .config import OperatorConfig
from .conversion import operator_reference
from .dependencies import require_cuda
from .inputs import build_inputs
from .nvml import NvmlDevice, PowerSampler
from .recipes import COLD_CACHE, RECIPE_VERSION, SUPPORTED, recipe


def load_cases(path):
    aliases = {
        "operator": "算子名",
        "in_n": "输入N",
        "in_m": "输入M",
        "in_k": "输入K",
        "out_n": "输出N",
        "out_m": "输出M",
        "out_k": "输出K",
    }
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result, seen = [], set()
    for row in rows:
        case = {}
        for key, old in aliases.items():
            raw = row.get(key, row.get(old, ""))
            if key == "operator":
                case[key] = str(raw).strip().upper()
            else:
                value = float(raw or 0)
                if not value.is_integer() or value < 0:
                    raise ValueError(f"Invalid case dimension {key}: {raw}")
                case[key] = int(value)
        if case["operator"] not in SUPPORTED:
            raise ValueError(f"Unsupported measurement recipe {case['operator']!r}")
        if case["in_n"] <= 0 or case["in_m"] <= 0:
            raise ValueError("Input N and M must be positive")
        if case["operator"] in {"GEMM", "LINEAR"} and case["in_k"] <= 0:
            raise ValueError("Matrix recipes require positive K")
        key = tuple(case.values())
        if key not in seen:
            seen.add(key)
            result.append(case)
    if not result:
        raise ValueError("No benchmark cases")
    return result


def _mean_power(samples):
    usable = samples[1:] if len(samples) > 1 else []
    if not usable:
        raise RuntimeError(
            "Insufficient power samples; increase the measurement interval"
        )
    return mean(sample["power_w"] for sample in usable)


class OperatorRunner:
    def __init__(self, config, device):
        self.config, self.nvml = config, device
        self.torch = require_cuda(config.device)
        self.device = self.torch.device(f"cuda:{config.device}")
        self.dtype = getattr(self.torch, config.dtype)
        self.flush_tensor = None

    def sync(self):
        self.torch.cuda.synchronize(self.device)

    def flush(self):
        torch = self.torch
        if self.flush_tensor is None:
            properties = torch.cuda.get_device_properties(self.device)
            l2 = getattr(properties, "L2_cache_size", 50 * 1024 * 1024)
            element_size = torch.empty((), dtype=self.dtype).element_size()
            self.flush_tensor = torch.randn(
                max(int(l2 * 8 / element_size), 1), device=self.device, dtype=self.dtype
            )
        self.flush_tensor.sum().item()
        self.flush_tensor.fill_(0)
        self.sync()

    def idle(self):
        torch, config = self.torch, self.config
        stop, errors = Event(), []
        tiny = torch.empty(1, device=self.device)

        def keepalive():
            try:
                while not stop.is_set():
                    tiny.fill_(0)
                    self.sync()
                    stop.wait(config.keepalive_ms / 1000)
            except Exception as exc:
                errors.append(exc)
                stop.set()

        thread = Thread(target=keepalive, daemon=True)
        thread.start()
        try:
            time.sleep(config.stabilization_ms / 1000)
            with PowerSampler(self.nvml, config.sampling_ms) as sampler:
                time.sleep(config.idle_seconds)
        finally:
            stop.set()
            thread.join()
        if errors:
            raise RuntimeError("CUDA keepalive failed") from errors[0]
        return {
            "kind": "cuda_context_keepalive_idle",
            "power_w": _mean_power(sampler.samples),
            "raw_samples": sampler.samples,
        }

    def _power_window(self, operation):
        config = self.config
        count = 0
        with PowerSampler(self.nvml, config.sampling_ms) as sampler:
            start = time.perf_counter()
            while (time.perf_counter() - start) * 1000 < config.measure_ms:
                operation(count)
                count += 1
            self.sync()
            elapsed = time.perf_counter() - start
        return count, elapsed, _mean_power(sampler.samples), sampler.samples

    def hot(self, operation, inputs, baseline):
        torch, config = self.torch, self.config
        start = time.perf_counter()
        while (time.perf_counter() - start) * 1000 < config.warmup_ms:
            operation(*inputs)
        self.sync()
        time.sleep(config.stabilization_ms / 1000)
        results = []
        for repeat in range(config.repeats):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            with PowerSampler(self.nvml, config.sampling_ms) as sampler:
                count = 0
                start = time.perf_counter()
                begin.record()
                while (time.perf_counter() - start) * 1000 < config.measure_ms:
                    operation(*inputs)
                    count += 1
                    if count % 100 == 0:
                        self.sync()
                self.sync()
                end.record()
                self.sync()
                event_s = begin.elapsed_time(end) / 1000
                wall_s = time.perf_counter() - start
            if count == 0:
                raise RuntimeError("Empty operator window")
            measured = operator_reference(
                event_s * 1000 / count,
                _mean_power(sampler.samples),
                baseline["power_w"],
                event_s,
                count,
            )
            results.append(
                {
                    **measured,
                    "repeat": repeat,
                    "wall_s": wall_s,
                    "time_source": "cuda_event_window_divided_by_iterations",
                    "baseline_kind": baseline["kind"],
                    "raw_samples": sampler.samples,
                }
            )
        return results

    def cold(self, operation, inputs):
        torch, config = self.torch, self.config

        def random_like(tensor):
            if torch.is_floating_point(tensor):
                return torch.randn_like(tensor)
            upper = max(int(tensor.max().item()) + 1, 1) if tensor.numel() else 1
            return torch.randint(
                0, upper, tensor.shape, device=tensor.device, dtype=tensor.dtype
            )

        results = []
        # Unlike the archive driver, every requested repetition includes its own
        # latency measurements, data pool, operator window and flush-only baseline.
        for repeat in range(config.repeats):
            latencies = []
            for _ in range(config.cold_iterations):
                current = [random_like(t) for t in inputs]
                self.flush()
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                begin.record()
                operation(*current)
                end.record()
                self.sync()
                latencies.append(begin.elapsed_time(end))
            latency = median(latencies)
            if latency <= 0:
                raise RuntimeError(
                    "Nonpositive measured latency; no latency floor is substituted"
                )
            pool = [[random_like(t) for t in inputs] for _ in range(10)]
            start = time.perf_counter()
            while (time.perf_counter() - start) * 1000 < config.warmup_ms:
                self.flush()
            time.sleep(config.stabilization_ms / 1000)

            def op_window(i):
                self.flush()
                operation(*pool[i % len(pool)])
                self.sync()

            count, elapsed, power, samples = self._power_window(op_window)
            base_count, base_elapsed, baseline, base_samples = self._power_window(
                lambda i: self.flush()
            )
            measured = operator_reference(latency, power, baseline, elapsed, count)
            results.append(
                {
                    **measured,
                    "repeat": repeat,
                    "baseline_kind": "flush_only",
                    "time_source": "median_of_separate_cold_cuda_events",
                    "latencies_ms": latencies,
                    "raw_samples": samples,
                    "baseline_window_s": base_elapsed,
                    "baseline_iterations": base_count,
                    "baseline_raw_samples": base_samples,
                }
            )
        return results


def benchmark_operators(csv_path, output, config=None):
    config = config or OperatorConfig()
    cases = load_cases(csv_path)
    torch = require_cuda(config.device)
    torch.manual_seed(config.seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "operator_measurements.json").exists():
        raise FileExistsError("Use a fresh output directory for each acquisition run")
    results, summaries = [], []
    with NvmlDevice(config.device, config.nvml_device) as device:
        runner = OperatorRunner(config, device)
        needs_hot = config.cold_cache != "force" and any(
            case["operator"] not in COLD_CACHE for case in cases
        )
        baseline = runner.idle() if needs_hot else None
        with torch.inference_mode():
            for i, case in enumerate(cases):
                if i:
                    time.sleep(config.cooldown_ms / 1000)
                inputs, extra = build_inputs(case, runner.device, runner.dtype)
                operation = recipe(case["operator"], extra)
                cold = config.cold_cache == "force" or case["operator"] in COLD_CACHE
                repetitions = (
                    runner.cold(operation, inputs)
                    if cold
                    else runner.hot(operation, inputs, baseline)
                )
                result = {
                    "case": case,
                    "recipe_version": RECIPE_VERSION,
                    "extra_parameters": extra,
                    "input_shapes": [list(t.shape) for t in inputs],
                    "cache_mode": "cold" if cold else "hot",
                    "repetitions": repetitions,
                }
                results.append(result)
                summary = {
                    **case,
                    "repeats": len(repetitions),
                    "dtype": config.dtype,
                    "recipe_version": RECIPE_VERSION,
                    "cache_mode": result["cache_mode"],
                    "baseline_kind": repetitions[0]["baseline_kind"],
                }
                for key in [
                    "time_per_iter_ms",
                    "net_power_w",
                    "per_call_energy_tp_j",
                    "net_window_j",
                ]:
                    summary[key] = median(row[key] for row in repetitions)
                summary["aggregation"] = (
                    "separate medians; product of medians need not equal median per-call energy"
                )
                summaries.append(summary)
                # Checkpoint completed cases without discarding raw samples.
                write_json(
                    output / "operator_measurements.json",
                    {
                        "schema": "llm_energy_operator_measurements_v1",
                        "config": asdict(config),
                        "device": device.identity,
                        "input_sha256": sha256(csv_path),
                        "torch_version": torch.__version__,
                        "cuda_version": torch.version.cuda,
                        "baseline": baseline,
                        "completed_cases": results,
                        "status": "new measurement under an explicit protocol; not an archived-paper rerun",
                    },
                )
    import pandas as pd

    pd.DataFrame(summaries).to_csv(output / "operator_summary.csv", index=False)
    return {"cases": len(results), "output": str(output)}
