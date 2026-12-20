"""Time /explain on the running API (default http://localhost:8000): N calls per model,
cycling through examples/*.json. Saves report/figures/explain_timing.csv and logs it to
each model's MLflow run (explanations/timing/)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from config import FIGURES_DIR  # noqa: E402
from mlflow_utils import get_client, get_run_id_for_alias  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("-n", type=int, default=100)
    args = ap.parse_args()

    clients = [json.loads(p.read_text(encoding="utf-8"))["client"]
               for p in sorted((ROOT / "examples").glob("*.json"))]
    s = requests.Session()
    health = s.get(f"{args.url}/health", timeout=10).json()
    rows, raw = [], []
    for alias in ("champion", "leaky"):
        s.post(f"{args.url}/explain?model={alias}", json=clients[0], timeout=30)  # warm-up
        comp, total, rtt = [], [], []
        for i in range(args.n):
            t0 = time.perf_counter()
            r = s.post(f"{args.url}/explain?model={alias}", json=clients[i % len(clients)], timeout=30)
            rtt.append((time.perf_counter() - t0) * 1000)
            r.raise_for_status()
            body = r.json()
            comp.append(body["computation_time_ms"])
            total.append(body["total_time_ms"])
        n_curves = len(body["ice"])
        for name, v in [("computation_time_ms", comp), ("total_time_ms", total),
                        ("client_round_trip_ms", rtt)]:
            v = np.array(v)
            rows.append({"model": alias, "version": health["models"][alias]["version"],
                         "metric": name, "n_calls": len(v), "n_ice_curves": n_curves,
                         "mean": v.mean(), "p50": np.percentile(v, 50),
                         "p95": np.percentile(v, 95), "max": v.max()})
        raw += [{"model": alias, "call": i, "computation_time_ms": c, "total_time_ms": t,
                 "client_round_trip_ms": q} for i, (c, t, q) in enumerate(zip(comp, total, rtt))]

    table = pd.DataFrame(rows)
    out = FIGURES_DIR / "explain_timing.csv"
    table.to_csv(out, index=False)
    raw_out = FIGURES_DIR / "explain_timing_raw.csv"
    pd.DataFrame(raw).to_csv(raw_out, index=False)

    client = get_client()
    for alias in ("champion", "leaky"):
        run_id = get_run_id_for_alias(alias)
        for p in (out, raw_out):
            client.log_artifact(run_id, str(p), artifact_path="explanations/timing")
        sel = table[(table.model == alias) & (table.metric == "computation_time_ms")].iloc[0]
        for k in ("mean", "p50", "p95"):
            client.log_metric(run_id, f"explain_computation_ms_{k}", float(sel[k]))

    pd.set_option("display.float_format", "{:.1f}".format)
    print(f"/explain timing, {args.n} calls per model against {args.url} (API in Docker):")
    print(table.to_string(index=False))
    print(f"Saved {out} and {raw_out.name}; logged to both model runs (explanations/timing/)")


if __name__ == "__main__":
    main()
