# Migration from the paper working copies

## Adopted numerical baseline

The baseline is the 2026-11-30 working copy, using `semantic_evidence_v5__hN__mse`. Historical hardcoded formulas, fractional normalization/attention discounts and general view candidates are not production defaults.

| Previous component | Package destination |
| --- | --- |
| `energy_models.py` | `modeling/functions.py` |
| `legacy_core.py` mapping and current grouping paths | `reconstruction/mapping.py`, `reconstruction/groups.py` |
| `aggregation.py` | `reconstruction/aggregation.py` |
| `graph_units.py` | `reconstruction/patterns.py` |
| `reconstruct_energy.py` stage reconstruction | `reconstruction/predictor.py` |
| Three duplicate correction-fit implementations | `modeling/correction.py` |
| `integration.py` | `api.py`, `reporting.py`, `artifacts.py`, `cli.py` |
| Offline `evaluate_graphs.py` and batch wrapper | `evaluation.py`, `evaluate` and `calibrate` commands |
| `refit_operators.py` full-data selection/fitting | `modeling/selection.py`, `modeling/fitting.py` |
| Original GPU recipes and input builder | `measurement/recipes.py`, `measurement/inputs.py` |
| Original GPU sampler and benchmark executor | `measurement/nvml.py`, `measurement/operators.py` |
| Historical whole-forward driver and hardware profiler | `measurement/forward.py`, `measurement/conversion.py` |
| Fixed-path paper experiment scripts | `experiments/` |

## Deliberate boundaries

- OperatorGraph remains the upstream exporter and static-work analyzer. No parser or model exporter is copied into this package.
- Source paths, model names, prompts, raw operator types and ordered operand metadata remain data. Presentation aliases do not override raw ONNX operations for schema-2.0 input.
- General view candidates retain their benchmark estimate in v5. Confirmed runtime evidence may override them. Materialized Reshape/Slice/Expand cannot use a calibrated view constant as a physical-copy model.
- Shared-input projection packing remains a guarded algebraic approximation. Semantic normalization/attention/activation/RoPE recognition alone does not discount energy or establish actual kernel fusion.
- Complete Linear recovery has priority over overlapping projection packing, preserving one disjoint energy partition.
- Grouped call dependencies and ordered operand uses serve different purposes. The adapter forwards OperatorGraph `input_names` to the numerical shared-input guard without replacing operand lists with parent sets.
- A positive final total is required by the adopted public predictor. Evidenced zero-energy call/group contributions remain zero internally. Unsupported or unavailable operations are errors, not known zeros.

## Calibration migration

The old source-byte signature is preserved in `source_calibration.json`. A new `calibration.json` is fitted on the unchanged fourteen references and bound to this package's kernels. The coefficient agrees with the old value to better than `1e-20`; default prediction validates the new registry, profile and implementation signatures.

`migration_comparison.json` records exact equality of all call audits, execution groups, semantic structure records and rule traces across fourteen conditions. It also compares independent, grouped and calibrated totals against the frozen API. `paper_replay.json` independently checks the bundled reference table, leave-one-model-out predictions, and fourteen measurement windows with 100 repeated forwards per window.

Git attributes explicitly disable newline conversion for frozen data because their hashes include the original bytes. Python files use LF line endings so the implementation signature is portable across source and wheel installs.

The Windows wheel check uses a workspace-local `TEMP`/`TMP` directory. On the tested managed machine, moving pip's temporary files from the default temporary directory into a `--target` directory retained permissions that blocked subsequent imports. Installing with the local temporary directory restored inherited workspace permissions; no numerical code or signature check was bypassed.

## Acquisition differences

Measurement functions are recovered as an explicit new protocol, not presented as newly collected paper data. Repetition handling, error reporting and raw-data retention have been improved. No GPU acquisition was performed while migrating. Hardware timing, NVML support and actual sampled energy accuracy still require a separate CUDA-machine verification.

The paper's archived reference conversion can be replayed from raw timestamps. The new live forward runner may initialize a CUDA context while resolving the CUDA/NVML UUID before its before-model-load baseline. It records this baseline scope instead of relabeling it as a pre-context measurement. Registry/calibration transfer across this protocol change is not automatic.

## Publishing scope

Publish this project directory as the repository root. The package, tests, small example, compressed archive inputs, parameter artefacts, source manifests and experiment scripts are included. Model weights, manuscript sources, downloaded papers, local output and repeated historical working copies remain outside the repository. No GitHub repository was created or pushed during this migration.
