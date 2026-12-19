"""Load the registered models by alias, re-score the test set and check that the
AUC matches the test_auc logged in the model's MLflow run."""
import sys

import mlflow
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import ALIAS_CHAMPION, ALIAS_LEAKY, ALL_FEATURES, TARGET, TEST_CSV
from features import prepare_X
from mlflow_utils import get_client, get_model_version_for_alias, model_uri_for_alias

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TOL = 1e-9


def main() -> int:
    client = get_client()
    test = pd.read_csv(TEST_CSV)
    ok = True
    for alias in (ALIAS_LEAKY, ALIAS_CHAMPION):
        mv = get_model_version_for_alias(alias)
        uri = model_uri_for_alias(alias)
        model = mlflow.sklearn.load_model(uri)
        features = list(model.feature_names_in_)
        assert set(features) <= set(ALL_FEATURES)
        auc = roc_auc_score(test[TARGET], model.predict_proba(prepare_X(test, features))[:, 1])
        logged = client.get_run(mv.run_id).data.metrics["test_auc"]
        match = abs(auc - logged) < TOL
        ok &= match
        print(f"{uri:40s} v{mv.version}  run={mv.run_id}  n_features={len(features)}  "
              f"includes_duration={mv.tags.get('includes_duration')}  "
              f"AUC reloaded={auc:.6f} logged={logged:.6f}  {'OK' if match else 'MISMATCH'}")
    print("All checks passed." if ok else "AUC MISMATCH: see above.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
