"""Train and register model A (all 16 features, incl. the leaky `duration`) and
model B (same model without `duration`), plus an unregistered `duration_only` run.

Everything is logged to the MLflow server (src/config.py). Re-running creates new
model versions and moves the aliases `leaky` (A) and `champion` (B) to them.
"""
import json
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from config import (
    ALIAS_CHAMPION, ALIAS_LEAKY, ALL_FEATURES, CATEGORICAL_FEATURES, EXPERIMENT_NAME,
    FIGURES_DIR, HGB_PARAMS, LEAK_FEATURE, MLFLOW_TRACKING_URI, N_BOOTSTRAP,
    NUMERIC_FEATURES, RANDOM_STATE, REGISTERED_MODEL_NAME, SPLIT_DESCRIPTION, TARGET,
    TEST_CSV, TRAIN_CSV,
)
from mlflow_utils import get_client

# Types in our own pipeline that skops does not trust by default. Reviewed: we build
# the model ourselves; TreePredictor holds HistGradientBoosting's fitted trees, and the
# fitted ColumnTransformer stores partial(check_array, ...) for the "passthrough" branch.
SKOPS_TRUSTED_TYPES = [
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.utils.validation.check_array",
    "functools.partial",
]

# MLflow prints emoji; avoid UnicodeEncodeError on Windows when output is redirected.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def make_pipeline(feature_list: list[str]) -> Pipeline:
    """Pipeline that takes the RAW DataFrame columns in `feature_list`.

    Categorical columns: OrdinalEncoder. NaN stays NaN and unseen categories become
    NaN; HistGradientBoosting handles NaN natively. Numeric columns: passthrough.

    Input contract: categorical columns must have a string dtype (as read by
    pd.read_csv). A column that is ALL missing in a small input (e.g. one API row with
    null) is float64 and fails to encode, so callers cast categoricals first:
    X.astype({c: "str" for c in CATEGORICAL_FEATURES if c in X}).
    """
    cat = [c for c in feature_list if c in CATEGORICAL_FEATURES]
    num = [c for c in feature_list if c in NUMERIC_FEATURES]
    unknown = set(feature_list) - set(cat) - set(num)
    if unknown:
        raise ValueError(f"Features not declared in config: {unknown}")

    cat_steps = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                               encoded_missing_value=np.nan)
    transformers = []
    if cat:
        transformers.append(("cat", cat_steps, cat))
    if num:
        transformers.append(("num", "passthrough", num))
    pre = ColumnTransformer(transformers, verbose_feature_names_out=False)
    pre.set_output(transform="pandas")

    clf = HistGradientBoostingClassifier(
        **HGB_PARAMS, categorical_features=cat or None, random_state=RANDOM_STATE
    )
    return Pipeline([("preprocess", pre), ("model", clf)])


def bootstrap_auc_ci(y, p, n=N_BOOTSTRAP, seed=RANDOM_STATE, alpha=0.05):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue  # single-class resample, AUC undefined
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return float(np.quantile(aucs, alpha / 2)), float(np.quantile(aucs, 1 - alpha / 2))


def pick_input_example(X: pd.DataFrame, n_plain: int = 3, n_extra: int = 2) -> pd.DataFrame:
    """A few raw test rows with missing values, but no column entirely missing.

    An all-missing column turns float64 after MLflow's JSON round trip and fails
    the encoder, so we add rows where poutcome (82% missing) is known.
    """
    rows = X.head(n_plain)
    if "poutcome" in X:
        rows = pd.concat([rows, X[X["poutcome"].notna()].head(n_extra)])
    all_missing = rows.columns[rows.isna().all()].tolist()
    if all_missing:
        raise ValueError(f"Input example has all-missing columns: {all_missing}")
    return rows


def roc_figure(curves: list[tuple[str, np.ndarray, np.ndarray]], title: str):
    """curves: (label, y_true, y_score)."""
    fig, ax = plt.subplots(figsize=(6, 6))
    for label, y, p in curves:
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, linewidth=2, label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def train_and_log(name, features, X_train, y_train, X_test, y_test, register_alias=None,
                  description=""):
    pipe = make_pipeline(features)
    pipe.fit(X_train[features], y_train)
    p_train = pipe.predict_proba(X_train[features])[:, 1]
    p_test = pipe.predict_proba(X_test[features])[:, 1]

    m = {
        "train_auc": roc_auc_score(y_train, p_train),
        "test_auc": roc_auc_score(y_test, p_test),
        "test_ap": average_precision_score(y_test, p_test),
    }
    m["test_auc_ci_low"], m["test_auc_ci_high"] = bootstrap_auc_ci(y_test, p_test)
    m["n_iter"] = pipe.named_steps["model"].n_iter_  # boosting rounds after early stopping
    includes_duration = LEAK_FEATURE in features

    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"model_role": name, "includes_duration": str(includes_duration).lower()})
        mlflow.log_params({
            **HGB_PARAMS,
            "model_class": "HistGradientBoostingClassifier",
            "features": ",".join(features),
            "n_features": len(features),
            "includes_duration": includes_duration,
            "seed": RANDOM_STATE,
            "split": SPLIT_DESCRIPTION,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_bootstrap": N_BOOTSTRAP,
        })
        mlflow.log_metrics(m)
        mlflow.log_dict({"features": features, "categorical": [c for c in features if c in CATEGORICAL_FEATURES]},
                        "features.json")
        fig = roc_figure([(f"{name} (test AUC={m['test_auc']:.3f})", y_test, p_test)],
                         f"ROC on test set: {name}")
        mlflow.log_figure(fig, "roc_curve.png")
        plt.close(fig)

        input_example = pick_input_example(X_test[features])
        # Signature from the full training set, so every column that can be missing
        # (job, education, contact, poutcome) is typed string (optional), not Any.
        signature = infer_signature(X_train[features], pipe.predict_proba(input_example))
        info = mlflow.sklearn.log_model(
            pipe,
            name="model",
            signature=signature,
            input_example=input_example,
            pyfunc_predict_fn="predict_proba",
            # MLflow 3.x saves sklearn models with skops (not pickle) and only loads types
            # listed here; they are stored in the MLmodel file and reused at load time.
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
            registered_model_name=REGISTERED_MODEL_NAME if register_alias else None,
        )
        run_id = run.info.run_id

    version = None
    if register_alias:
        client = get_client()
        version = info.registered_model_version
        client.update_model_version(REGISTERED_MODEL_NAME, version, description=description)
        client.set_model_version_tag(REGISTERED_MODEL_NAME, version, "includes_duration",
                                     str(includes_duration).lower())
        client.set_model_version_tag(REGISTERED_MODEL_NAME, version, "test_auc", f"{m['test_auc']:.4f}")
        client.set_registered_model_alias(REGISTERED_MODEL_NAME, register_alias, version)

    return {"name": name, "features": features, "metrics": m, "p_test": p_test,
            "run_id": run_id, "version": version, "alias": register_alias}


def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    train, test = pd.read_csv(TRAIN_CSV), pd.read_csv(TEST_CSV)
    X_train, y_train = train[ALL_FEATURES], train[TARGET]
    X_test, y_test = test[ALL_FEATURES], test[TARGET]
    features_b = [c for c in ALL_FEATURES if c != LEAK_FEATURE]

    results = [
        train_and_log(
            "A_all_features", ALL_FEATURES, X_train, y_train, X_test, y_test,
            register_alias=ALIAS_LEAKY,
            description="Model A: HistGradientBoosting on all 16 features INCLUDING `duration` "
                        "(call length, known only after the call). Leaky reference model, "
                        "not deployable.",
        ),
        train_and_log(
            "B_no_duration", features_b, X_train, y_train, X_test, y_test,
            register_alias=ALIAS_CHAMPION,
            description="Model B: same pipeline and hyperparameters WITHOUT `duration` "
                        "(15 features). Honest, deployable model.",
        ),
        train_and_log("duration_only", [LEAK_FEATURE], X_train, y_train, X_test, y_test),
    ]
    res = {r["name"]: r for r in results}

    # Comparison figure A vs B -> report/figures and B's run
    a, b = res["A_all_features"], res["B_no_duration"]
    fig = roc_figure([
        (f"A: all 16 features (AUC={a['metrics']['test_auc']:.3f})", y_test, a["p_test"]),
        (f"B: without duration (AUC={b['metrics']['test_auc']:.3f})", y_test, b["p_test"]),
    ], "ROC on test set: A (with duration) vs B (without)")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "roc_A_vs_B.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    with mlflow.start_run(run_id=b["run_id"]):
        mlflow.log_artifact(str(out))

    # Summary
    print("\n" + "=" * 96)
    print(f"{'model':16s} {'n_feat':>6s} {'iters':>5s} {'train AUC':>9s} {'test AUC [95% CI]':>26s} "
          f"{'test AP':>8s}  version / alias")
    for r in results:
        m = r["metrics"]
        reg = f"v{r['version']} @{r['alias']}" if r["version"] else "(not registered)"
        print(f"{r['name']:16s} {len(r['features']):6d} {m['n_iter']:5d} {m['train_auc']:9.4f} "
              f"{m['test_auc']:.4f} [{m['test_auc_ci_low']:.4f}, {m['test_auc_ci_high']:.4f}] "
              f"{m['test_ap']:8.4f}  {reg}")
    print("=" * 96)
    for r in results:
        print(f"{r['name']:16s} run_id = {r['run_id']}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
