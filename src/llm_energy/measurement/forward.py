"""Independent no-cache forward measurement using the NVML energy counter."""

from dataclasses import asdict
from pathlib import Path
import time

from llm_energy.artifacts import write_json
from .config import ForwardConfig
from .conversion import forward_reference
from .dependencies import require_cuda, require_torch
from .nvml import NvmlDevice


def _idle_counter(device, seconds):
    start = time.perf_counter()
    before = device.energy_j()
    time.sleep(seconds)
    after = device.energy_j()
    elapsed = time.perf_counter() - start
    delta = after - before
    if delta < 0 or elapsed <= 0:
        raise RuntimeError("Invalid idle energy-counter window")
    return {
        "counter_start_j": before,
        "counter_end_j": after,
        "wall_s": elapsed,
        "power_w": delta / elapsed,
        "kind": "before_model_load; CUDA context may already exist for UUID device selection",
    }


def measure_forward(
    model_path, prompt, output, config=None, *, trust_remote_code=False, dtype="auto"
):
    config = config or ForwardConfig()
    model_path = Path(model_path)
    if not model_path.is_dir():
        raise ValueError("Provide a local Hugging Face model directory")
    torch = require_torch()
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Forward measurement requires installation with [measure]"
        ) from exc
    if dtype not in {"auto", "float16", "bfloat16", "float32"}:
        raise ValueError("Unsupported model dtype")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "forward_measurements.json").exists():
        raise FileExistsError("Use a fresh output directory for each acquisition run")
    records = []
    with NvmlDevice(config.device, config.nvml_device) as device:
        baseline = _idle_counter(device, config.idle_seconds)
        torch = require_cuda(config.device)
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=trust_remote_code
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=trust_remote_code,
            torch_dtype="auto" if dtype == "auto" else getattr(torch, dtype),
        )
        model.eval().to(f"cuda:{config.device}")
        model.config.use_cache = False
        inputs = tokenizer(prompt, return_tensors="pt")
        ids = inputs["input_ids"].to(f"cuda:{config.device}")
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(ids.device)

        def sync():
            torch.cuda.synchronize(config.device)

        with torch.inference_mode():
            for condition, condition_ids in [
                ("full_prompt_no_cache", ids),
                ("single_token_probe_no_cache", ids[:, -1:]),
            ]:
                kwargs = {"use_cache": False}
                if (
                    config.input_interface == "input_ids_and_attention_mask"
                    and attention_mask is not None
                ):
                    kwargs["attention_mask"] = (
                        attention_mask
                        if condition == "full_prompt_no_cache"
                        else attention_mask[:, -1:]
                    )
                for window in range(config.windows):
                    sync()
                    time.sleep(config.cooldown_seconds)
                    warmup_start = time.perf_counter()
                    while time.perf_counter() - warmup_start < config.warmup_seconds:
                        model(condition_ids, **kwargs)
                        sync()
                    sync()
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    started = time.perf_counter()
                    e0 = device.energy_j()
                    begin.record()
                    for _ in range(config.repeats):
                        model(condition_ids, **kwargs)
                        sync()
                    end.record()
                    sync()
                    e1 = device.energy_j()
                    elapsed = time.perf_counter() - started
                    event = begin.elapsed_time(end) / 1000
                    result = forward_reference(
                        e1 - e0, baseline["power_w"], elapsed, event, config.repeats
                    )
                    records.append(
                        {
                            "model": model_path.name,
                            "condition": condition,
                            "window": window,
                            "input_token_ids": condition_ids.tolist(),
                            "use_cache": False,
                            "counter_start_j": e0,
                            "counter_end_j": e1,
                            **result,
                        }
                    )
                    write_json(
                        output / "forward_measurements.json",
                        {
                            "schema": "llm_energy_forward_measurements_v1",
                            "model_source": str(model_path),
                            "prompt": prompt,
                            "config": asdict(config),
                            "device": device.identity,
                            "trust_remote_code": trust_remote_code,
                            "local_files_only": True,
                            "model_dtype": str(next(model.parameters()).dtype),
                            "torch_version": torch.__version__,
                            "cuda_version": torch.version.cuda,
                            "baseline": baseline,
                            "windows": records,
                            "status": "new protocol; archived H100 calibration is not automatically transferable",
                        },
                    )
    import pandas as pd

    frame = pd.DataFrame(records)
    if (frame.adjusted_per_forward_j <= 0).any():
        raise RuntimeError(
            "Nonpositive measured reference; raw windows saved, no positive-reference CSV produced"
        )
    references = frame.groupby(["model", "condition"], as_index=False).agg(
        measured_j=("adjusted_per_forward_j", "mean"),
        independent_windows=("window", "count"),
    )
    references.to_csv(output / "references.csv", index=False)
    return {
        "conditions": len(references),
        "windows": len(records),
        "output": str(output),
    }
