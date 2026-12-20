"""Write examples/*.json: real client rows from the TEST set (deterministic: first match).

Each file: {"description", "row_id", "y_true", "client": {16 raw features, null = missing}}.
POST the "client" object to /predict or /explain.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from config import ALL_FEATURES, ROW_ID, TARGET, TEST_CSV  # noqa: E402

OUT = ROOT / "examples"


def to_json_row(r: pd.Series) -> dict:
    out = {}
    for f in ALL_FEATURES:
        v = r[f]
        out[f] = None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)
    return out


def main():
    t = pd.read_csv(TEST_CSV)
    picks = [
        ("short_call_no", "Short call (< 90 s), did not subscribe",
         (t.duration < 90) & (t[TARGET] == 0) & t.contact.notna()),
        ("long_call_yes", "Long call (> 600 s), subscribed",
         (t.duration > 600) & (t[TARGET] == 1) & t.contact.notna() & t.poutcome.isna()),
        ("poutcome_success", "Previous campaign succeeded (poutcome = success)",
         t.poutcome.eq("success")),
        ("missing_contact", "Contact channel missing (unknown)", t.contact.isna() & t.job.notna()),
    ]
    OUT.mkdir(exist_ok=True)
    used = set()
    for name, desc, mask in picks:
        r = t[mask & ~t[ROW_ID].isin(used)].iloc[0]
        used.add(r[ROW_ID])
        doc = {"description": desc, "row_id": int(r[ROW_ID]), "y_true": int(r[TARGET]),
               "client": to_json_row(r)}
        (OUT / f"{name}.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"examples/{name}.json  row_id={doc['row_id']} y={doc['y_true']} "
              f"duration={doc['client']['duration']} contact={doc['client']['contact']} "
              f"poutcome={doc['client']['poutcome']}")


if __name__ == "__main__":
    main()
