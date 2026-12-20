"""Print the key results from MLflow: test AUC of A and B, registered versions and aliases,
top-5 permutation importance, and the time-split AUCs. --json writes them to a file
(used to compare a fresh run with the expected numbers)."""
import argparse
import json
import sys
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from config import (  # noqa: E402
    ALIAS_CHAMPION, ALIAS_LEAKY, EXPERIMENT_NAME, MLFLOW_TRACKING_URI, REGISTERED_MODEL_NAME,
)
from mlflow_utils import get_client, get_model_version_for_alias  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TIME_SPLIT_KEYS = ["B_random_auc", "B_time_auc", "B_no_month_day_random_auc", "B_no_month_day_time_auc"]


def collect() -> dict:
    c = get_client()
    out = {"tracking_uri": MLFLOW_TRACKING_URI, "models": {}}
    for tag, alias in (("A", ALIAS_LEAKY), ("B", ALIAS_CHAMPION)):
        mv = get_model_version_for_alias(alias)
        m = c.get_run(mv.run_id).data.metrics
        csv = next(f.path for f in c.list_artifacts(mv.run_id, "explanations/permutation_importance")
                   if f.path.endswith(".csv"))
        perm = pd.read_csv(mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path=csv))
        out["models"][tag] = {
            "alias": alias, "version": int(mv.version), "run_id": mv.run_id,
            "test_auc": round(m["test_auc"], 4),
            "test_auc_ci": [round(m["test_auc_ci_low"], 4), round(m["test_auc_ci_high"], 4)],
            "test_ap": round(m["test_ap"], 4),
            "top5": [[r.feature, round(r.importance_mean, 4), round(r.importance_std, 4)]
                     for r in perm.sort_values("rank").head(5).itertuples()],
        }
    rm = c.get_registered_model(REGISTERED_MODEL_NAME)
    out["registered_versions"] = sorted(int(v.version) for v in
                                        c.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'"))
    out["aliases"] = {a: int(v) for a, v in rm.aliases.items()}
    exp = c.get_experiment_by_name(EXPERIMENT_NAME)
    ts = c.search_runs([exp.experiment_id], filter_string="tags.mlflow.runName = 'time_split_check'",
                       order_by=["attributes.start_time DESC"], max_results=1)[0]
    out["time_split"] = {k: round(ts.data.metrics[k], 4) for k in TIME_SPLIT_KEYS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="also write the results to this JSON file")
    args = ap.parse_args()
    out = collect()
    print(f"MLflow: {out['tracking_uri']}")
    for tag, m in out["models"].items():
        top = ", ".join(f"{f} {mean:.4f}±{std:.4f}" for f, mean, std in m["top5"])
        print(f"Model {tag} @{m['alias']:8s} v{m['version']}: test AUC {m['test_auc']:.4f} "
              f"[{m['test_auc_ci'][0]:.4f}, {m['test_auc_ci'][1]:.4f}], AP {m['test_ap']:.4f}")
        print(f"   top-5: {top}")
    print(f"Registered versions of {REGISTERED_MODEL_NAME}: {out['registered_versions']}, "
          f"aliases: {out['aliases']}")
    ts = out["time_split"]
    print(f"Time split: B random {ts['B_random_auc']:.4f} -> time {ts['B_time_auc']:.4f}; "
          f"B without month/day random {ts['B_no_month_day_random_auc']:.4f} -> time "
          f"{ts['B_no_month_day_time_auc']:.4f}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
