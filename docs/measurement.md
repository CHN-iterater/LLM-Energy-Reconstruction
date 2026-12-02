# Measurement protocols

## Operator power windows

`operator_power_windows_v1` uses the retained `archive_recipes_v1` definitions. Time is milliseconds, power is watts, and energy is joules. The raw result keeps:

- Requested dimensions, actual tensor shapes, dtype, cache policy, seed and recipe version.
- Each complete repetition and its individual latency measurements.
- Raw power queries with monotonic and wall-clock timestamps, temperature, clocks and utilization.
- Gross window energy, signed and clipped net power, net window energy and two per-call conversions.

Hot-cache measurements subtract a CUDA-context keepalive idle baseline. Cold-cache measurements use separately measured flush-only power as background and separately timed cold operator latency. These baselines are different physical references. The net-power clipping inherited from the archive is recorded explicitly; the signed difference is retained as well.

For each repetition:

`E_call_tp_J = latency_ms * net_power_W * 1e-3`

`E_call_window_J = net_window_J / iterations`

The two values need not agree, particularly for a cold-cache protocol with separate latency and power windows. Summary statistics are independent medians; multiplying two medians need not reproduce the median per-call energy.

The cold path now performs the configured number of complete repetitions. This fixes a historical driver behavior that always returned one cold repetition. Cache flushing uses the dtype's actual element size, including bfloat16. No positive latency floor is silently substituted. Unsupported cases and failed acquisition are reported as failures.

SQRT and RECIPROCAL include absolute value and epsilon addition. CAST performs a round trip. TRANSPOSE materializes contiguous output. Embedding has a shape-dependent branch and coupled index count. These are recipe semantics, not claims that an arbitrary graph primitive is physically equivalent. Altered recipes need new calibration.

## Independent forward counters

`independent_forward_counter_v1` loads a local model and evaluates full-prompt and last-token-probe inputs separately, with `use_cache=False`. Default input interface is `input_ids_only`; including an attention mask is a separate recorded setting. No generation-length multiplier is supported.

Each window records cumulative counter endpoints, idle reference power, wall time, CUDA Event time, repeated-forward count, token IDs, model dtype and device identity. The conversion is:

`dynamic_window_J = counter_delta_J - idle_power_W * wall_seconds`

`adjusted_per_forward_J = dynamic_window_J * min(event_seconds / wall_seconds, 1) / repeats`

This is an empirical event/wall-time adjustment. It is not an independently measured kernel-energy decomposition. Signed adjusted values are retained; a nonpositive value prevents generation of a positive-reference CSV. Unsupported or failed counters raise an error rather than generating zero measurements or claiming a sampled-power fallback.

The before-model-load baseline may be measured after CUDA initialization for UUID device selection. The output records that scope. The archived pre-context idle baseline remains a separate replay definition. Independent windows are repeated complete measurement windows; repeated forwards within one window are not independent windows.

## Device and sampler limits

The backend maps the logical CUDA device to the physical NVML device by UUID. `--nvml-device` provides an explicit physical-index mapping when UUID lookup is unavailable; verify the index against CUDA visibility settings on the measurement machine.

The query interval is not the sensor's internal update or averaging interval. Retaining raw queries makes repeated values and gaps inspectable; it does not establish sensor bandwidth. Measurement execution, CUDA timings, NVML lifecycle and energy accuracy require hardware verification. The bundled CPU tests verify conversions, input guards and repeated-window orchestration only.
