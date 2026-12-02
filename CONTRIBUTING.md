# Contributing

Install the development dependencies and run the CPU checks:

```bash
python -m pip install -e ".[dev]"
python -m ruff check src tests experiments tools
python -m pytest
python -m llm_energy verify --output output/verification.json
```

Workbook import and figures additionally need `[workbooks,reports]`. CUDA acquisition uses separate `[measure]` dependencies and hardware checks; it is not required for the offline test suite.

Keep changes scoped to the package, documentation and tests. Preserve archived inputs and their provenance. Do not replace missing measurements with zeros or describe a structural approximation as verified kernel fusion.

Numerical changes require an explicit algorithm/version decision and comparison against archived call/group audits, prediction totals and model-held-out results. Calibration artefacts are bound to numerical source bytes. Recalibrate only after the change has been reviewed and documented; do not disable the consistency checks to retain an old coefficient.

Write code, comments, CLI output and project documentation in English. Retain prompts, model names and source paths as supplied data. Keep Torch, Transformers, ONNX and NVML out of offline imports.

Generated files belong under `output/`. Keep model weights, local environments, build products and caches out of commits. Git attributes intentionally preserve the original bytes of frozen package data.

For a complete local archive/build/install check, install `[dev,reports]` and run:

```bash
python tools/check_release.py --install-mode target
```

This uses local artefacts and host scientific dependencies. See `docs/runtime_retest.md` for the tested environment and the managed-host restriction encountered during the original release checks.
