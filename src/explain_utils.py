"""Reusable explanation helpers (used by explain_global.py and later by the API's /explain).

All inputs go through features.prepare_X, so a grid value can be a category string,
a number, or NaN (= missing / "unknown"), and the model sees the same dtypes as in training.
"""
import numpy as np
import pandas as pd

from config import CATEGORICAL_FEATURES
from features import prepare_X

MONTH_ORDER = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MISSING_LABEL = "missing"  # how NaN ("unknown" in the raw data) is labelled in plots


def ice_curves(model, X: pd.DataFrame, feature: str, grid) -> np.ndarray:
    """ICE matrix: shape (n_rows, len(grid)), P(y=1) for every row of X with `feature`
    set to each grid value (all other features kept). The PDP is its column mean."""
    grid = list(grid)
    n, g = len(X), len(grid)
    rep = X.iloc[np.repeat(np.arange(n), g)].reset_index(drop=True)
    # object column so numbers, strings and NaN can all be assigned; prepare_X re-types it
    rep[feature] = pd.Series(np.tile(np.array(grid, dtype=object), n), dtype=object)
    if feature not in CATEGORICAL_FEATURES:
        rep[feature] = pd.to_numeric(rep[feature])
    proba = model.predict_proba(prepare_X(rep, list(model.feature_names_in_)))[:, 1]
    return proba.reshape(n, g)


def ice_for_instance(model, row_df: pd.DataFrame, feature: str, grid):
    """ICE curve of ONE instance: (grid, predicted probabilities along the grid).

    row_df: a one-row DataFrame of raw feature values (missing = NaN/None)."""
    if len(row_df) != 1:
        raise ValueError(f"row_df must have exactly one row, got {len(row_df)}")
    grid = list(grid)
    return grid, ice_curves(model, row_df, feature, grid)[0]


def categorical_grid(model, feature: str) -> list:
    """The categories the fitted model knows for `feature` (month in calendar order),
    plus NaN at the end if the feature had missing values in training."""
    enc = model.named_steps["preprocess"].named_transformers_["cat"]
    cats = list(enc.categories_[list(enc.feature_names_in_).index(feature)])
    has_missing = any(pd.isna(c) for c in cats)
    cats = [c for c in cats if not pd.isna(c)]
    if feature == "month":
        cats = [m for m in MONTH_ORDER if m in cats]
    return cats + ([np.nan] if has_missing else [])


def numeric_grid(values: pd.Series, feature: str, n_points: int = 60) -> np.ndarray:
    """A non-degenerate grid for a numeric feature.

    - pdays: -1 ("never contacted", ~82% of rows) plus a grid over the REAL contact gaps
      (1st-99th percentile of pdays > 0), so the -1 jump and the real range both show.
    - duration: 0 to the 99th percentile.
    - others: unique values in [1st, 99th percentile] if few, else a linear grid.
    """
    v = values.dropna().astype(float)
    if feature == "pdays":
        pos = v[v > 0]
        lo, hi = np.quantile(pos, [0.01, 0.99])
        return np.concatenate([[-1.0], np.unique(np.round(np.linspace(lo, hi, n_points - 1)))])
    if feature == "duration":
        return np.unique(np.round(np.linspace(0, np.quantile(v, 0.99), n_points)))
    lo, hi = np.quantile(v, [0.01, 0.99])
    uniq = np.unique(v[(v >= lo) & (v <= hi)])
    return uniq if len(uniq) <= n_points else np.linspace(lo, hi, n_points)


def grid_label(value) -> str:
    return MISSING_LABEL if pd.isna(value) else str(value)
