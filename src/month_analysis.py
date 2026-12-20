"""Report question 3: is any feature suspicious in the same way as duration?

1. Per month (full dataset): number of calls and subscription rate.
2. Time-ordered check: rows are in chronological order (row_id). Train B's pipeline on
   the first 80% and test on the last 20%, and compare with the random stratified split.
   Repeat for B without month and day_of_week.
Logged as an unregistered MLflow run "time_split_check"; figures/tables in report/figures.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import (
    ALL_FEATURES, EXPERIMENT_NAME, FIGURES_DIR, LEAK_FEATURE, MLFLOW_TRACKING_URI,
    RANDOM_STATE, RAW_CSV, ROW_ID, TARGET, TEST_CSV, TRAIN_CSV,
)
from explain_utils import MONTH_ORDER
from features import prepare_X
from train import bootstrap_auc_ci, make_pipeline

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TIME_TRAIN_FRACTION = 0.80
FEATURES_B = [f for f in ALL_FEATURES if f != LEAK_FEATURE]
FEATURES_B_NO_DATE = [f for f in FEATURES_B if f not in ("month", "day_of_week")]


def month_table(df: pd.DataFrame) -> pd.DataFrame:
    t = (df.groupby("month")[TARGET].agg(n_calls="size", subscription_rate="mean")
         .reindex(MONTH_ORDER).reset_index())
    t["share_of_calls"] = t["n_calls"] / t["n_calls"].sum()
    return t


def month_figure(t: pd.DataFrame, overall_rate: float):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(t["month"], t["n_calls"], color="tab:blue", alpha=0.75, label="number of calls")
    ax.set_ylabel("Number of calls", color="tab:blue")
    ax2 = ax.twinx()
    ax2.plot(t["month"], t["subscription_rate"], color="tab:red", marker="o", linewidth=2,
             label="subscription rate")
    ax2.axhline(overall_rate, color="tab:red", linestyle=":", linewidth=1,
                label=f"overall rate {overall_rate:.3f}")
    ax2.set_ylabel("Subscription rate (y=1)", color="tab:red")
    ax2.set_ylim(0, max(0.55, t["subscription_rate"].max() * 1.1))
    lines = ax.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="upper right")
    ax.set_title("Calls and subscription rate per month (full dataset, 45,211 calls)")
    fig.tight_layout()
    return fig


def decile_table(df_time: pd.DataFrame) -> pd.DataFrame:
    """Per time decile (10 equal-size blocks of row_id): share of missing contact,
    subscription rate, and the dominant months."""
    d = df_time.assign(decile=pd.qcut(df_time[ROW_ID], 10, labels=range(1, 11)).astype(int))
    t = d.groupby("decile").agg(
        row_id_from=(ROW_ID, "min"), row_id_to=(ROW_ID, "max"), n=(ROW_ID, "size"),
        contact_missing_share=("contact", lambda s: s.isna().mean()),
        subscription_rate=(TARGET, "mean"),
        top_months=("month", lambda s: ",".join(s.value_counts().index[:3])),
    ).reset_index()
    return t


def decile_figure(t: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = t["decile"]
    ax.bar(x - 0.2, t["contact_missing_share"], 0.4, color="tab:grey", label="share of missing contact")
    ax.bar(x + 0.2, t["subscription_rate"], 0.4, color="tab:red", label="subscription rate")
    ax.set_xticks(x, [f"D{i}" for i in x])
    ax.set_xlabel("Time decile (by row_id: D1 = earliest 10% of calls, D10 = latest)")
    ax.set_ylabel("Share")
    ax.set_ylim(0, 1)
    ax.axvline(8.5, color="black", linestyle="--", linewidth=1)
    ax.text(8.55, 0.95, "time-split test (last 20%)", va="top", fontsize=9)
    ax.legend(loc="upper left")
    ax.set_title("Missing contact and subscription rate over time")
    fig.tight_layout()
    return fig


def fit_auc(features, train, test):
    pipe = make_pipeline(features).fit(prepare_X(train, features), train[TARGET])
    p = pipe.predict_proba(prepare_X(test, features))[:, 1]
    auc = roc_auc_score(test[TARGET], p)
    lo, hi = bootstrap_auc_ci(test[TARGET], p)
    return auc, lo, hi


def time_split_figure(df_time: pd.DataFrame, cut: int, results: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.4, 1]})
    roll = df_time[TARGET].rolling(1000, center=True, min_periods=200).mean()
    ax1.plot(df_time[ROW_ID], roll, color="tab:red", linewidth=1.5)
    ax1.axvline(cut, color="black", linestyle="--", linewidth=1)
    ax1.text(cut, ax1.get_ylim()[1] * 0.95, "  80% / 20% time cut", va="top")
    ax1.set_xlabel("row_id (original order = time, May 2008 to Nov 2010)")
    ax1.set_ylabel("Subscription rate (rolling 1,000 calls)")
    ax1.set_title("Subscription rate over time")

    x = np.arange(len(results))
    w = 0.38
    for i, (split, color) in enumerate([("random", "tab:blue"), ("time", "tab:orange")]):
        aucs = results[f"{split}_auc"]
        err = [aucs - results[f"{split}_ci_low"], results[f"{split}_ci_high"] - aucs]
        bars = ax2.bar(x + (i - 0.5) * w, aucs, w, yerr=err, capsize=3, color=color,
                       label=f"{split} split")
        ax2.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    ax2.set_xticks(x, results["model"])
    ax2.set_ylim(0.5, 1.0)
    ax2.set_ylabel("Test ROC AUC [95% CI]")
    ax2.set_title("Random vs time-ordered split")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    return fig


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    full = pd.read_csv(RAW_CSV)
    full.insert(0, ROW_ID, full.index)

    # 1. month table + figure
    mt = month_table(full)
    overall = full[TARGET].mean()
    mt_path = FIGURES_DIR / "month_calls_and_rate.csv"
    mt.to_csv(mt_path, index=False)
    fig_m_path = FIGURES_DIR / "month_calls_and_rate.png"
    month_figure(mt, overall).savefig(fig_m_path, dpi=150, bbox_inches="tight")
    plt.close("all")

    # 2. random vs time-ordered split
    train_r, test_r = pd.read_csv(TRAIN_CSV), pd.read_csv(TEST_CSV)
    df_time = full.sort_values(ROW_ID).reset_index(drop=True)
    cut_idx = int(len(df_time) * TIME_TRAIN_FRACTION)
    train_t, test_t = df_time.iloc[:cut_idx], df_time.iloc[cut_idx:]
    cut_row_id = int(test_t[ROW_ID].iloc[0])

    rows = []
    for name, feats in [("B", FEATURES_B), ("B without month, day_of_week", FEATURES_B_NO_DATE)]:
        r = fit_auc(feats, train_r, test_r)
        t = fit_auc(feats, train_t, test_t)
        rows.append({"model": name, "n_features": len(feats),
                     "random_auc": r[0], "random_ci_low": r[1], "random_ci_high": r[2],
                     "time_auc": t[0], "time_ci_low": t[1], "time_ci_high": t[2],
                     "auc_drop_random_to_time": r[0] - t[0]})
    res = pd.DataFrame(rows)
    res_path = FIGURES_DIR / "time_split_check.csv"
    res.to_csv(res_path, index=False)
    fig_t_path = FIGURES_DIR / "time_split_check.png"
    time_split_figure(df_time, cut_row_id, res).savefig(fig_t_path, dpi=150, bbox_inches="tight")
    plt.close("all")

    # 3. missing contact and subscription rate per time decile
    dt = decile_table(df_time)
    dt_path = FIGURES_DIR / "contact_missing_by_decile.csv"
    dt.to_csv(dt_path, index=False)
    fig_d_path = FIGURES_DIR / "contact_missing_by_decile.png"
    decile_figure(dt).savefig(fig_d_path, dpi=150, bbox_inches="tight")
    plt.close("all")

    months_in_test = test_t["month"].value_counts().reindex(MONTH_ORDER).dropna().astype(int)
    split_info = {
        "random_train_pos_rate": train_r[TARGET].mean(), "random_test_pos_rate": test_r[TARGET].mean(),
        "time_train_pos_rate": train_t[TARGET].mean(), "time_test_pos_rate": test_t[TARGET].mean(),
    }

    # MLflow run (not registered)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="time_split_check") as run:
        mlflow.set_tags({"model_role": "time_split_check", "registered": "false"})
        mlflow.log_params({
            "model": "B pipeline (make_pipeline), same HGB_PARAMS",
            "random_split": "stratified 80/20, random_state=42 (data/train.csv, data/test.csv)",
            "time_split": f"sorted by {ROW_ID}; first {TIME_TRAIN_FRACTION:.0%} train, last "
                          f"{1 - TIME_TRAIN_FRACTION:.0%} test (row_id >= {cut_row_id})",
            "features_B": ",".join(FEATURES_B),
            "features_B_no_date": ",".join(FEATURES_B_NO_DATE),
            "seed": RANDOM_STATE,
            "time_test_months": ",".join(f"{m}:{n}" for m, n in months_in_test.items()),
        })
        for r in rows:
            key = "B" if r["model"] == "B" else "B_no_month_day"
            for k in ("random_auc", "random_ci_low", "random_ci_high", "time_auc", "time_ci_low",
                      "time_ci_high", "auc_drop_random_to_time"):
                mlflow.log_metric(f"{key}_{k}", r[k])
        mlflow.log_metrics(split_info)
        for p in (mt_path, fig_m_path, res_path, fig_t_path, dt_path, fig_d_path):
            mlflow.log_artifact(str(p), artifact_path="month_analysis")
        mlflow.log_metrics({f"contact_missing_share_D{r.decile}": r.contact_missing_share
                            for r in dt.itertuples()})
        run_id = run.info.run_id

    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.width", 160)
    print("Per month (full dataset):")
    print(mt.to_string(index=False))
    print(f"overall subscription rate: {overall:.4f}")
    print(f"\nTime split: train row_id < {cut_row_id} ({len(train_t)} rows), test row_id >= {cut_row_id} ({len(test_t)} rows)")
    print("Months in the time-ordered test set:", {m: int(n) for m, n in months_in_test.items()})
    print("Positive rates:", {k: round(float(v), 4) for k, v in split_info.items()})
    print(res.to_string(index=False))
    print("\nMissing contact and subscription rate per time decile:")
    print(dt.to_string(index=False))
    print(f"\ntime_split_check run_id = {run_id}")
    print(f"Saved {mt_path.name}, {fig_m_path.name}, {res_path.name}, {fig_t_path.name} in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
