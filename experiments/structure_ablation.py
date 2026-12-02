"""Evaluate current-rule ablations, refitting the correction in every model fold."""

import argparse
from pathlib import Path

import pandas as pd

from llm_energy.artifacts import DATA, load_registry, write_json
from llm_energy.evaluation import leave_model_out, scores
from llm_energy.modeling.correction import fit_residual
from llm_energy.reconstruction.adapter import discover_graphs, load_records
from llm_energy.reconstruction.aggregation import (
    apply_linear_recovery,
    map_configuration,
)
from llm_energy.reconstruction.groups import reconstruct_stage


VARIANTS = {
    "adopted_v5": ({"weight_transpose", "gemm_merge"}, True),
    "no_linear": ({"weight_transpose", "gemm_merge"}, False),
    "no_gemm_merge": ({"weight_transpose"}, True),
    "restored_views": ({"view", "weight_transpose", "gemm_merge"}, True),
    "no_weight_transpose": ({"gemm_merge"}, True),
    "independent": (set(), False),
    "scale_only": (set(), False),
}


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    _, registry = load_registry()
    records = load_records(discover_graphs(DATA / "graphs"))
    references = pd.read_csv(DATA / "expected_predictions.csv")
    metrics, all_folds, terms = [], [], []
    for variant, (rules, linear) in VARIANTS.items():
        rows = []
        for record in records:
            result = reconstruct_stage(
                record.nodes,
                registry["models"],
                enabled_rules=rules,
                strict_guards=True,
                configuration_mapper=map_configuration,
            )
            if linear:
                result = apply_linear_recovery(record.nodes, registry["models"], result)
            rows.append(
                {
                    "model": record.model.lower(),
                    "condition": record.condition,
                    "operator_j": (
                        0.0 if variant == "scale_only" else result["operator_j"]
                    ),
                    "h_n": result["h_n"],
                }
            )
        frame = pd.DataFrame(rows).merge(
            references[["model", "condition", "measured_j"]],
            on=["model", "condition"],
            validate="one_to_one",
        )
        frame["variant"] = variant
        terms.extend(frame.to_dict("records"))
        folds = leave_model_out(frame)
        folds["variant"] = variant
        all_folds.extend(folds.to_dict("records"))
        full_fit = fit_residual(frame)
        metrics.append(
            {
                "variant": variant,
                "all_reference_coefficient": full_fit["coefficients"][0],
                **scores(folds.measured_j, folds.predicted_j),
            }
        )
    pd.DataFrame(terms).to_csv(output / "condition_operator_terms.csv", index=False)
    pd.DataFrame(all_folds).to_csv(output / "per_fold_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    write_json(
        output / "protocol.json",
        {
            "profile": "semantic_evidence_v5",
            "counterfactual_view_handling": "candidate only; not verified runtime evidence",
            "calibration": "Each variant refits hN/mse independently in every held-out model fold",
        },
    )
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
