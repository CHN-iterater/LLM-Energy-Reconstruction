"""Configuration-group selection, preserving archive seeds and tolerance."""

import numpy as np
from .functions import fit_model, predict, grouped_folds, metrics


def choose_variant(x, t, p, family, variants, seed, trace, context):
    if len(variants) == 1:
        return variants[0]
    folds = grouped_folds(x, 3, seed)
    scores = []
    for variant in variants:
        pred = np.empty(len(x))
        for fold in sorted(set(folds)):
            train, test = folds != fold, folds == fold
            model = fit_model(x[train], t[train], p[train], family, variant)
            pred[test] = predict(model, x[test])[2]
        score = metrics(t * p * 1e-3, pred)["log_rmse"]
        trace.append(dict(**context, variant=variant, inner_log_rmse=score))
        scores.append(score)
    best = min(scores)
    # Variants are ordered from simplest to most complex. This tolerance is fixed.
    return next(v for v, s in zip(variants, scores) if s <= best * 1.02 + 1e-12)
