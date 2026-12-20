"""API tests (in-process FastAPI TestClient). Needs the MLflow server with the
registered models: docker compose up -d mlflow, then `pytest -v` from the repo root."""
import json
import sys
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from api.main import app  # noqa: E402
from features import prepare_X  # noqa: E402
from mlflow_utils import get_client, model_uri_for_alias  # noqa: E402

EXAMPLES = sorted((ROOT / "examples").glob("*.json"))
ALIASES = ["champion", "leaky"]
TOL = 1e-12


def load_example(path):
    return json.loads(path.read_text(encoding="utf-8"))["client"]


@pytest.fixture(scope="module")
def api():
    with TestClient(app) as c:  # runs the lifespan: loads both models from MLflow
        yield c


@pytest.fixture(scope="module")
def pipelines():
    """The registered pipelines, loaded independently of the API."""
    get_client()
    return {a: mlflow.sklearn.load_model(model_uri_for_alias(a)) for a in ALIASES}


def test_examples_exist():
    assert len(EXAMPLES) >= 3


def test_health(api):
    r = api.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert set(body["models"]) == set(ALIASES)
    assert all(m["version"] >= 1 for m in body["models"].values())


def test_model_info(api):
    body = api.get("/model-info").json()
    assert body["leaky"]["includes_duration"] and not body["champion"]["includes_duration"]
    assert "duration" not in body["champion"]["features"]
    for info in body.values():
        assert len(info["permutation_importance_top10"]) == 10
        assert info["test_auc_ci"][0] < info["test_auc"] < info["test_auc_ci"][1]


@pytest.mark.parametrize("alias", ALIASES)
@pytest.mark.parametrize("example", EXAMPLES, ids=lambda p: p.stem)
def test_predict_matches_pipeline(api, pipelines, alias, example):
    client = load_example(example)
    r = api.post(f"/predict?model={alias}", json=client)
    assert r.status_code == 200, r.text
    pipe = pipelines[alias]
    expected = pipe.predict_proba(prepare_X(pd.DataFrame([client]), list(pipe.feature_names_in_)))[0, 1]
    assert abs(r.json()["probability"] - expected) < TOL
    assert r.json()["model"]["alias"] == alias


@pytest.mark.parametrize("alias", ALIASES)
@pytest.mark.parametrize("example", EXAMPLES, ids=lambda p: p.stem)
def test_explain_ice_sanity(api, alias, example):
    """On every ICE curve, the value at the client's own feature value equals /predict."""
    client = load_example(example)
    p = api.post(f"/predict?model={alias}", json=client).json()["probability"]
    r = api.post(f"/explain?model={alias}", json=client)
    assert r.status_code == 200, r.text
    body = r.json()
    assert abs(body["probability"] - p) < TOL
    features = [c["feature"] for c in body["ice"]]
    expected_first = (["duration"] if alias == "leaky" else []) + ["pdays", "month"]
    assert features[:len(expected_first)] == expected_first and len(features) == len(expected_first) + 2
    for c in body["ice"]:
        assert len(c["grid"]) == len(c["probability"])
        i = c["client_index"]
        own = client[c["feature"]]
        assert c["grid"][i] == ("missing" if own is None else own)
        assert abs(c["probability"][i] - p) < TOL, c["feature"]
        assert c["client_probability"] == c["probability"][i]
    assert len(body["global_importance_top5"]) == 5
    assert 0 < body["computation_time_ms"] <= body["total_time_ms"]


def test_bad_month_is_rejected(api):
    client = load_example(EXAMPLES[0]) | {"month": "mai"}
    r = api.post("/predict", json=client)
    assert r.status_code == 422
    assert any(e["loc"][-1] == "month" for e in r.json()["detail"])


def test_unknown_field_is_rejected(api):
    r = api.post("/predict", json=load_example(EXAMPLES[0]) | {"y": 1})
    assert r.status_code == 422


def test_leaky_requires_duration(api):
    client = load_example(EXAMPLES[0]) | {"duration": None}
    assert api.post("/predict?model=leaky", json=client).status_code == 422
    assert api.post("/predict?model=champion", json=client).status_code == 200


def test_champion_ignores_duration(api):
    client = load_example(EXAMPLES[0])
    p1 = api.post("/predict?model=champion", json=client | {"duration": 5}).json()["probability"]
    p2 = api.post("/predict?model=champion", json=client | {"duration": 3000}).json()["probability"]
    assert p1 == p2


def test_missing_categoricals_accepted(api):
    client = load_example(EXAMPLES[0]) | {"job": None, "education": None, "contact": None,
                                          "poutcome": None}
    for alias in ALIASES:
        r = api.post(f"/explain?model={alias}", json=client)
        assert r.status_code == 200, r.text
        contact = [c for c in r.json()["ice"] if c["feature"] == "contact"]
        if contact:
            assert contact[0]["client_value"] == "missing"
