"""Build equal-weight targets from an already computed factor cross-section."""

import numpy as np
import pandas as pd

FACTOR_NAMES = ("tension", "attention", "tide", "peak", "forest")
FACTOR_DIRECTIONS = pd.Series(dict(tension=1, attention=-1, tide=-1, peak=1, forest=-1))
MIN_CROSS_SECTION = 30


def standardize(values):
    if len(values.columns) != len(FACTOR_NAMES) or set(values.columns) != set(FACTOR_NAMES):
        raise ValueError("expected one column per declared factor")
    if not values.index.is_unique:
        raise ValueError("expected one row per symbol")

    complete = values.loc[:, list(FACTOR_NAMES)].replace([np.inf, -np.inf], np.nan).dropna()
    if len(complete) < MIN_CROSS_SECTION:
        return complete.iloc[:0]

    clipped = complete.clip(complete.quantile(0.01), complete.quantile(0.99), axis=1)
    oriented = clipped * FACTOR_DIRECTIONS
    scale = oriented.std(ddof=0)
    if scale.eq(0).any():
        return oriented.iloc[:0]
    return (oriented - oriented.mean()) / scale


def top_decile_weights(scores):
    eligible = scores.replace([np.inf, -np.inf], np.nan).dropna()
    if not eligible.index.is_unique:
        raise ValueError("expected one score per symbol")
    if len(eligible) < MIN_CROSS_SECTION:
        return pd.Series(dtype=float)

    ranked = eligible.sort_index().sort_values(kind="stable")
    count = len(ranked) // 10
    return pd.Series(1 / count, index=ranked.tail(count).index)
