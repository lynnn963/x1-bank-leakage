"""Inference service: /predict and /explain for the registered models.

Both models are loaded from MLflow by alias at startup (champion = B, leaky = A),
together with their version, test AUC, permutation importance and ICE grids.
Input preparation and ICE reuse src/features.prepare_X and src/explain_utils.

Run locally (from the repo root, MLflow on localhost:5000):
    uvicorn api.main:app --port 8000
"""
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path

# MLflow's HTTP client retries silently with exponential backoff (minutes by default).
# Keep its retries short so the startup loop below enforces the ~60 s limit and logs attempts.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi import FastAPI, HTTPException, Query  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import (  # noqa: E402
    ALIAS_CHAMPION, ALIAS_LEAKY, CATEGORICAL_FEATURES, LEAK_FEATURE, MLFLOW_TRACKING_URI,
)
from explain_utils import categorical_grid, grid_label, ice_for_instance  # noqa: E402
from features import prepare_X  # noqa: E402
from mlflow_utils import get_client, get_model_version_for_alias, model_uri_for_alias  # noqa: E402

from .schemas import (  # noqa: E402
    ALLOWED_CATEGORIES, ClientFeatures, ExplainResponse, IceCurve, ImportanceItem, ModelInfo,
    ModelRef, PredictResponse,
)

log = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

STARTUP_TIMEOUT_S = float(os.environ.get("MLFLOW_STARTUP_TIMEOUT", "60"))
ART_PERM = "explanations/permutation_importance"
ART_GRIDS = "explanations/grids/ice_grids.json"
N_EXTRA_ICE_FEATURES = 2

MODELS: dict[str, dict] = {}


class ModelAlias(str, Enum):
    champion = ALIAS_CHAMPION
    leaky = ALIAS_LEAKY


# ---------- loading ----------
def load_bundle(alias: str) -> dict:
    client = get_client()
    mv = get_model_version_for_alias(alias)
    model = mlflow.sklearn.load_model(model_uri_for_alias(alias))
    metrics = client.get_run(mv.run_id).data.metrics

    csv = next(f.path for f in client.list_artifacts(mv.run_id, ART_PERM) if f.path.endswith(".csv"))
    perm = pd.read_csv(mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path=csv))
    perm = perm.sort_values("rank").reset_index(drop=True)
    grids = mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/{ART_GRIDS}")["grids"]

    features = list(model.feature_names_in_)
    fixed = ([LEAK_FEATURE] if LEAK_FEATURE in features else []) + ["pdays", "month"]
    ice_features = fixed + [f for f in perm["feature"] if f not in fixed][:N_EXTRA_ICE_FEATURES]
    check_schema_matches_model(model, features)
    return {
        "alias": alias, "version": int(mv.version), "run_id": mv.run_id, "model": model,
        "features": features, "includes_duration": LEAK_FEATURE in features,
        "test_auc": metrics["test_auc"],
        "test_auc_ci": [metrics["test_auc_ci_low"], metrics["test_auc_ci_high"]],
        "perm": perm, "grids": grids, "ice_features": ice_features,
        "categorical_grids": {f: categorical_grid(model, f)
                              for f in features if f in CATEGORICAL_FEATURES},
    }


def check_schema_matches_model(model, features):
    """The API's allowed category values must be exactly what the model was trained on."""
    for f in features:
        if f in CATEGORICAL_FEATURES:
            known = {c for c in categorical_grid(model, f) if not pd.isna(c)}
            if known != ALLOWED_CATEGORIES[f]:
                raise RuntimeError(f"Schema/model mismatch for {f}: {sorted(known ^ ALLOWED_CATEGORIES[f])}")


def load_all_with_retry():
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    attempt = 0
    while True:
        attempt += 1
        try:
            bundles = {a.value: load_bundle(a.value) for a in ModelAlias}
            break
        except Exception as e:  # MLflow not ready yet, network, ...
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Could not load models from {MLFLOW_TRACKING_URI} "
                                   f"within {STARTUP_TIMEOUT_S:.0f}s") from e
            log.warning("Attempt %d: MLflow not ready (%s: %s); retrying in 3 s",
                        attempt, type(e).__name__, str(e)[:150])
            time.sleep(3)
    for b in bundles.values():
        log.info("Loaded %s v%d (run %s, test AUC %.4f, %d features, ICE: %s) from %s",
                 b["alias"], b["version"], b["run_id"], b["test_auc"], len(b["features"]),
                 ",".join(b["ice_features"]), MLFLOW_TRACKING_URI)
    return bundles


@asynccontextmanager
async def lifespan(app: FastAPI):
    MODELS.clear()
    MODELS.update(load_all_with_retry())
    yield
    MODELS.clear()


app = FastAPI(
    title="X1 Bank Marketing: predict and explain",
    description="Term-deposit subscription models. `champion` = model B (without duration, "
                "deployable); `leaky` = model A (with duration, for demonstrating the leak).",
    version="1.0",
    lifespan=lifespan,
)


# ---------- helpers ----------
def get_bundle(alias: ModelAlias) -> dict:
    return MODELS[alias.value]


def client_frame(client: ClientFeatures, b: dict) -> pd.DataFrame:
    if b["includes_duration"] and client.duration is None:
        raise HTTPException(status_code=422,
                            detail="duration is required for model=leaky (it is ignored for champion)")
    return prepare_X(pd.DataFrame([client.model_dump()]), b["features"])


def predict_proba(b: dict, X: pd.DataFrame) -> float:
    return float(b["model"].predict_proba(X)[0, 1])


def ice_curve(b: dict, X: pd.DataFrame, feature: str) -> IceCurve:
    value = X[feature].iloc[0]
    if feature in CATEGORICAL_FEATURES:
        grid = list(b["categorical_grids"][feature])
        if pd.isna(value):
            idx = next((i for i, g in enumerate(grid) if pd.isna(g)), None)
            if idx is None:  # missing never seen in training for this feature: add it
                grid.append(float("nan"))
                idx = len(grid) - 1
        else:
            idx = grid.index(value)
        _, probs = ice_for_instance(b["model"], X, feature, grid)
        labels = [grid_label(g) for g in grid]
        return IceCurve(feature=feature, kind="categorical", grid=labels,
                        probability=probs.tolist(), client_value=labels[idx], client_index=idx,
                        client_probability=float(probs[idx]))
    v = float(value)
    grid = sorted(set(b["grids"][feature]) | {v})  # the client's own value is on the curve
    idx = grid.index(v)
    _, probs = ice_for_instance(b["model"], X, feature, grid)
    return IceCurve(feature=feature, kind="numeric", grid=grid, probability=probs.tolist(),
                    client_value=v, client_index=idx, client_probability=float(probs[idx]))


def importance_items(b: dict, n: int) -> list[ImportanceItem]:
    return [ImportanceItem(**r) for r in b["perm"].head(n)[
        ["feature", "importance_mean", "importance_std", "rank"]].to_dict("records")]


# ---------- endpoints ----------
@app.get("/health")
def health():
    return {"status": "ok" if len(MODELS) == len(ModelAlias) else "loading",
            "mlflow_tracking_uri": MLFLOW_TRACKING_URI,
            "models": {a: {"version": b["version"], "run_id": b["run_id"]} for a, b in MODELS.items()}}


@app.get("/model-info", response_model=dict[str, ModelInfo])
def model_info():
    return {a: ModelInfo(alias=a, version=b["version"], run_id=b["run_id"],
                         includes_duration=b["includes_duration"], test_auc=b["test_auc"],
                         test_auc_ci=b["test_auc_ci"], features=b["features"],
                         ice_features=b["ice_features"],
                         permutation_importance_top10=importance_items(b, 10))
            for a, b in MODELS.items()}


@app.post("/predict", response_model=PredictResponse)
def predict(client: ClientFeatures, model: ModelAlias = Query(ModelAlias.champion)):
    b = get_bundle(model)
    p = predict_proba(b, client_frame(client, b))
    return PredictResponse(probability=p, model=ModelRef(alias=b["alias"], version=b["version"]))


@app.post("/explain", response_model=ExplainResponse)
def explain(client: ClientFeatures, model: ModelAlias = Query(ModelAlias.champion)):
    t_start = time.perf_counter()
    b = get_bundle(model)
    X = client_frame(client, b)
    p = predict_proba(b, X)

    t0 = time.perf_counter()
    curves = [ice_curve(b, X, f) for f in b["ice_features"]]
    computation_ms = (time.perf_counter() - t0) * 1000

    response = ExplainResponse(
        probability=p, model=ModelRef(alias=b["alias"], version=b["version"]), ice=curves,
        global_importance_top5=importance_items(b, 5), computation_time_ms=computation_ms,
        total_time_ms=0.0,
    )
    response.total_time_ms = (time.perf_counter() - t_start) * 1000
    return response
