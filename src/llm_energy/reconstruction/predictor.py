"""One-condition reconstruction; empirical correction is reported separately."""

from .aggregation import aggregate, map_configuration, PROFILE
from .groups import reconstruct_stage as independent_stage


def call_configuration(node):
    return map_configuration(node, cat_input_fix=True)


def reconstruct_stage(nodes, models, coefficient=0.0, execution_corrections=True):
    if execution_corrections:
        result = aggregate(nodes, models, PROFILE)
    else:
        result = independent_stage(
            nodes,
            models,
            execution_corrections=False,
            configuration_mapper=call_configuration,
            strict_guards=True,
        )
        result["aggregation_profile"] = "independent_sum_v3"
    residual = float(coefficient) * result["h_n"]
    result.update(
        coefficient=float(coefficient),
        residual_j=residual,
        predicted_j=result["operator_j"] + residual,
    )
    return result
