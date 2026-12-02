# Project conventions

- Write code, comments, CLI messages and project documentation in English. Preserve archived filenames and prompts as provenance data.
- Keep the original project, archived inputs, manuscript and sibling OperatorGraph unchanged.
- Use `semantic_evidence_v5` and `microbenchmark_nmk_v3` for the adopted replay. Historical candidates are not production defaults.
- Keep independent full-prompt and single-token-probe forwards cache-disabled. Do not extrapolate probes into cached generation.
- Keep independent energy, execution-group energy and the signed empirical correction separate. Energy groups must partition calls exactly once.
- Do not treat structural candidates as verified kernel fusion or physical copies.
- Keep GPU and model-loading dependencies out of package imports and offline prediction.
- Keep raw measurement windows, baseline definitions and per-call quantities separate, with explicit units and protocol versions.
- Verify migration against bundled archived graphs and reference predictions. Rebind calibration artefacts after numerical-kernel changes; never bypass signature checks.
- Run `python -m pytest` and `python -m llm_energy verify --output output/verification.json` before delivery. GPU acquisition requires a separate CUDA-machine run; CPU validation does not establish hardware measurement accuracy.
