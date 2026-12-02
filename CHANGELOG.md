# Changelog

## 0.1.0 — 2026-12-02

- Package the adopted `semantic_evidence_v5` reconstruction as `llm_energy`, with the `llm-energy` CLI.
- Separate optional GPU acquisition, operator modeling, graph adaptation, execution grouping, calibration, evaluation and reproduction experiments.
- Read archived schema-1.0 graphs and OperatorGraph schema-2.0 exports, preserving raw operations and ordered inputs.
- Bundle 26 operator functions, 1,368 scan records, seven compressed graphs and fourteen reference conditions with source hashes.
- Bind empirical calibration to the registry, aggregation specification and numerical implementation.
- Include source-distribution resources, examples, tests, reproducible experiment scripts and a local release-check helper.
- Verify 41 tests and full operator refitting, preserving the archived model parameters and predictions. GPU acquisition remains outside the hardware validation performed for this release.
