# LLM Energy Reconstruction

An independent Python package for operator-based GPU energy reconstruction. It connects archived measurements and versioned operator functions to call graphs exported by [LLM Operator Graph](https://github.com/CHN-iterater/LLM-Operator-Graph).

The adopted replay uses `semantic_evidence_v5`, `microbenchmark_nmk_v3`, and an `hN / mse` signed empirical correction. The package reports the independent operator sum, execution-group energy, empirical correction and final prediction separately.

## Installation

Python 3.10 or later is required. Offline analysis needs NumPy, SciPy and pandas; it does not load Torch, Transformers, ONNX or NVML.

```bash
python -m pip install -e ".[test]"
llm-energy --help
llm-energy verify --output output/verification.json
python -m pytest
```

Use `python -m llm_energy` if the console script is not on your PATH. Acquisition extras require a suitable CUDA-enabled PyTorch installation and an NVIDIA GPU; installing the extras alone does not establish GPU support.

```bash
python -m pip install -e ".[measure,workbooks,reports]"
```

## Offline prediction

Predict a small OperatorGraph schema-2.0 example without applying the empirical correction:

```bash
llm-energy predict examples/graph_v2.json --condition full_prompt_no_cache --operators-only --output output/example.json
```

Consume a model exported by the existing OperatorGraph project:

```bash
llm-energy predict path/to/full_prompt_graph.json path/to/single_token_probe_graph.json --output output/model.json
```

The two files describe independent forwards. Full-prompt inputs and last-token probes are cache-disabled; the probe is not cached autoregressive decoding. Generic `forward` graphs require an explicit `--condition`. Cached generation, unknown tensor extents, unsupported raw operations and custom ONNX domains are rejected rather than assigned zero energy.

The bundled calibration comes from the archived H100 data and is suitable for reproducing those results. Applying it to other graphs, devices, dtypes or export configurations is an extrapolation. Record matching inputs and obtain new calibration where the execution or measurement protocol changes.

For a custom operator registry, supply matching calibration or use `--operators-only`. `--independent` omits both execution-structure and empirical corrections.

## Calibration and evaluation

Commands default to the bundled seven-model archive when graph and reference paths are omitted:

```bash
llm-energy evaluate --output output/evaluation
llm-energy calibrate --output output/calibration.json
```

For another dataset:

```bash
llm-energy evaluate --graphs path/to/graphs --references path/to/references.csv --output output/new-evaluation
llm-energy calibrate --graphs path/to/graphs --references path/to/references.csv --output output/new-calibration.json
```

Reference CSVs require `model`, `condition`, and `measured_j`. Both conditions of each held-out model stay out of training together. Outputs separate held-out predictions from all-reference calibration; the scale-only baseline uses the same folds and references.

Calibration artefacts bind the registry bytes, aggregation specification, package version and numerical implementation. Changing a numerical kernel requires verification and recalibration, rather than disabling the consistency check.

## Operator modeling and tables

```bash
llm-energy fit-operators --output output/operator-fit
llm-energy fit-operators --keys ADD --output output/add-fit
llm-energy prepare-scans path/to/archived-workbooks --output output/imported-scans.csv
llm-energy extract-operators examples/graph_v2.json --condition full_prompt_no_cache --output output/operators.csv
llm-energy estimate-table output/operators.csv --output output/independent-energy.csv
```

Fitting uses the archived three-fold configuration-group selection, the original seed and the simplest model within 2% of the best log-energy RMSE, followed by full-data fitting. Duplicate N/M/K configurations do not cross selection folds. The default does not rerun or report the historical outer-fold operator evaluation that was removed from the paper.

The operator table is an independent-call calculation. Its sum must not be described as a structure-corrected or empirically calibrated whole-model prediction.

## New GPU acquisition

```bash
llm-energy benchmark-operators --csv examples/operators.csv --device 0 --repeats 3 --output output/new-operators
llm-energy measure-forward path/to/local-model --device 0 --repeats 100 --windows 3 --output output/new-forwards
```

The sampler identifies the physical NVML device by CUDA UUID. If that UUID is unavailable, explicitly provide the matching physical index with `--nvml-device`. Model loading is local-only; `--trust-remote-code` is opt-in. The default forward input interface is `input_ids_only`, matching OperatorGraph export; `--input-interface input_ids_and_attention_mask` records a different interface explicitly.

Operator acquisition retains 25 archive-compatible recipes, with distinct CUDA-context keepalive and flush-only baseline types. Every cold-cache repetition now includes its own latency and power windows. Raw samples, requested repetitions, actual input shapes, window quantities and per-call quantities are retained. The historical 26-entry function registry also contains `TRANSPOSE2RESHAPE`; the acquisition runner does not claim a separately registered recipe for it.

Forward acquisition records counter endpoints, idle background, wall time, CUDA Event time, input tokens and repetitions. It uses a versioned new protocol and does not silently fall back to zero when counters are unavailable. Its before-model-load baseline may follow CUDA context initialization for UUID selection, so it is not claimed to exactly reproduce the archive's pre-context idle baseline. GPU acquisition has not been validated on hardware in this migration; CPU tests cover protocol conversion and orchestration only.

See [measurement protocols](docs/measurement.md) for definitions and limitations.

## Reproduction experiments

After installation, these scripts use only the package and bundled data:

```bash
python experiments/reproduce_paper.py --output output/paper
python experiments/structure_ablation.py --output output/ablation
python experiments/training_composition.py --output output/composition
python experiments/plot_evaluation.py output/paper/evaluation/held_out_predictions.csv --output output/figures
```

The ablation refits each variant in each held-out-model fold. Training-composition and polynomial-correction experiments are sensitivity analyses, not independent validation of a selected best candidate. Plotting exports new comparison figures; it does not overwrite or claim byte-identical reproduction of the manuscript's styled figures.

## Architecture and provenance

| Component | Responsibility |
| --- | --- |
| `measurement/` | Optional acquisition, explicit protocols and pure unit conversions |
| `modeling/` | Operator functions, selection, fitting and shared correction fitting |
| `reconstruction/` | Schema adaptation, dimensions, semantic candidates and disjoint execution groups |
| `api.py` | Public offline prediction |
| `evaluation.py` | Reference matching, calibration and model-held-out evaluation |
| `artifacts.py` | Portable resources and version binding |
| `reporting.py` | English operator tables |
| `experiments/` | Reproducible research analyses through package APIs |

The package bundles 26 fitted functions, 1,368 selected scan records, seven compressed call graphs, fourteen reference conditions and source measurement-window records. Inputs remain byte-preserved, including original provenance strings and line endings. See [migration details](docs/migration.md), [source manifest](docs/source_manifest.json), [exact call/group comparison](docs/migration_comparison.json), and [archived replay](docs/paper_replay.json).

The original materials, paper, frozen implementation and sibling OperatorGraph repository remain unchanged. This directory can be used as the root of a separate GitHub repository; local model weights, build outputs and repeated historical working copies are excluded.

## Release verification

The latest Windows/Python 3.13.9 check passed 41 tests, refitted all 26 functions on the 1,368 archived scan points with identical model parameters, and replayed all 14 graph/reference conditions. Source distributions now include the examples, experiments, tests and documentation in addition to the package data.

For local release checks with the host scientific dependencies:

```bash
python -m pip install -e ".[dev,reports]"
python tools/check_release.py --install-mode target
```

The helper checks a local Git export, builds a source distribution and a wheel from it, installs the local wheel without package-index access, and exercises the installed console commands away from the source directory. `--full-fit` requests all functions rather than the default ADD fitting smoke test. The output is kept beneath `output/` and excluded from Git. No remote Git operation is requested.

See [runtime retest](docs/runtime_retest.md) for exact results and limitations. GPU acquisition is outside this CPU-only validation. The configured GitHub Actions Python matrix has not yet been run on GitHub.
