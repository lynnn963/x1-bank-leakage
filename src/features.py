"""The ONE place that prepares raw input for the models.

Training, verify_models, the explanation scripts and the API all call prepare_X();
nothing else casts columns, so the models always see identically typed inputs.
"""
import pandas as pd

from config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

CATEGORICAL_DTYPE = "str"    # pandas 3 default string dtype: StringDtype(na_value=nan)
NUMERIC_DTYPE = "float64"


def prepare_X(df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Return a copy of `df` (optionally only `features`, in that order) with
    categorical columns as pandas string dtype and numeric columns as float64.

    Missing values stay missing, never become text:
    - categorical: NaN and None -> NaN (isna() is True), not the string "nan". This
      also fixes a column that is entirely missing (e.g. one API row with null), which
      pandas would type as float64 and the OrdinalEncoder could not encode.
    - numeric: NaN/None -> NaN. float64 (not int64) because int64 cannot hold NaN and
      sklearn's partial dependence refuses integer columns. The model itself converts
      to float64 internally, so predictions are unchanged.
    A non-numeric value in a numeric column raises an error.
    """
    X = df[features].copy() if features is not None else df.copy()
    dtypes = {c: CATEGORICAL_DTYPE for c in CATEGORICAL_FEATURES if c in X.columns}
    dtypes |= {c: NUMERIC_DTYPE for c in NUMERIC_FEATURES if c in X.columns}
    return X.astype(dtypes)
