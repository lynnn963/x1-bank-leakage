"""Global explanations of the REGISTERED models (loaded by alias):

1. Permutation importance on the TEST set (ROC AUC, 20 repeats).
2. PDP + ICE: numeric features with sklearn (raw and centered), categorical features
   with explain_utils.ice_curves (sklearn refuses ICE for categoricals).
3. Before/after comparison of A (with duration) and B (without).

Every plot/table is logged into the run of the model version it explains
(explanations/...), and copied to report/figures/.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.inspection import PartialDependenceDisplay, permutation_importance

from config import (
    ALIAS_CHAMPION, ALIAS_LEAKY, CATEGORICAL_FEATURES, FIGURES_DIR, LEAK_FEATURE,
    RANDOM_STATE, TARGET, TEST_CSV,
)
from explain_utils import categorical_grid, grid_label, ice_curves, numeric_grid
from features import prepare_X
from mlflow_utils import get_client, get_model_version_for_alias, model_uri_for_alias

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

N_REPEATS = 20
ICE_SAMPLE = 300
MODELS = {"A": ALIAS_LEAKY, "B": ALIAS_CHAMPION}
MODEL_LABEL = {"A": "A (all 16 features, with duration)", "B": "B (15 features, without duration)"}
ART_PERM = "explanations/permutation_importance"
ART_PDP = "explanations/pdp_ice"
ART_CMP = "explanations/comparison"
ART_GRIDS = "explanations/grids"  # read by the API
# Points at which the PDP/ICE shape is summarised (numeric features not listed: 10/50/90th pct)
SUMMARY_POINTS = {"duration": [100, 600, 1200], "pdays": [-1, 30, 90, 180, 365, 400, 500]}


def save_and_log(client, run_id, fig_or_df, filename, artifact_path):
    """Save a figure (PNG) or DataFrame (CSV) to report/figures and log it to the run."""
    path = FIGURES_DIR / filename
    if isinstance(fig_or_df, pd.DataFrame):
        fig_or_df.to_csv(path, index=False)
    else:
        fig_or_df.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig_or_df)
    client.log_artifact(run_id, str(path), artifact_path=artifact_path)
    return path


# ---------- 1. permutation importance ----------
def compute_permutation(model, X, y):
    r = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=N_REPEATS,
                               random_state=RANDOM_STATE)
    df = pd.DataFrame({"feature": X.columns, "importance_mean": r.importances_mean,
                       "importance_std": r.importances_std})
    df = df.sort_values("importance_mean", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    reps = pd.DataFrame(r.importances.T, columns=X.columns)  # (N_REPEATS, n_features)
    return df, reps


def plot_permutation_box(df, reps, tag, auc):
    order = df["feature"].tolist()[::-1]  # most important at the top
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(order) + 1.6))
    ax.boxplot([reps[f] for f in order], orientation="horizontal", tick_labels=order,
               widths=0.6, medianprops={"color": "tab:red"})
    ax.axvline(0, color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel(f"Drop in test ROC AUC when the feature is shuffled ({N_REPEATS} repeats)")
    ax.set_title(f"Permutation importance on the test set: model {MODEL_LABEL[tag]}\n"
                 f"baseline test AUC = {auc:.3f}")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


# ---------- 2. PDP + ICE ----------
def plot_numeric_pdp_ice(model, X, feature, grid, tag):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, centered in zip(axes, [False, True]):
        disp = PartialDependenceDisplay.from_estimator(
            model, X, [feature], kind="both", subsample=ICE_SAMPLE, random_state=RANDOM_STATE,
            # keyed by column POSITION: from_estimator converts names to indices before
            # partial_dependence looks up custom_values, so a name key is silently ignored
            custom_values={X.columns.get_loc(feature): grid}, centered=centered, ax=ax,
            ice_lines_kw={"color": "tab:blue", "alpha": 0.12, "linewidth": 0.6},
            pd_line_kw={"color": "tab:red", "linewidth": 2.5},
        )
        plotted = disp.pd_results[0]["grid_values"][0]
        if not np.allclose(plotted, grid):  # guard against the silent fallback above
            raise RuntimeError(f"PDP grid for {feature} is not the requested grid")
        sub = disp.axes_[0, 0]
        sub.set_ylabel("P(y=1) minus P at the first grid value" if centered else "Predicted P(y=1)")
        sub.set_title(("Centered " if centered else "") + f"PDP + ICE ({ICE_SAMPLE} test rows)")
        if feature == "pdays":
            sub.axvline(-1, color="grey", linestyle=":", linewidth=1)
            sub.set_xlabel("pdays (-1 = never contacted before)")
    fig.suptitle(f"Model {MODEL_LABEL[tag]}: {feature}", y=1.02)
    return fig


def plot_categorical_pdp_ice(feature, labels, pd_full, ice, tag):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(labels))
    ax1.bar(x, pd_full, color="tab:blue")
    ax1.set_xticks(x, labels, rotation=45, ha="right")
    ax1.set_ylabel("Partial dependence: mean predicted P(y=1)")
    ax1.set_title("PDP per category (all test rows)")
    ax2.plot(x, ice.T, color="tab:blue", alpha=0.12, linewidth=0.6)
    ax2.plot(x, ice.mean(axis=0), color="tab:red", linewidth=2.5, marker="o",
             label=f"mean of the {len(ice)} ICE lines")
    ax2.set_xticks(x, labels, rotation=45, ha="right")
    ax2.set_ylabel("Predicted P(y=1)")
    ax2.set_title(f"ICE: {len(ice)} test rows, feature set to each category")
    ax2.legend(loc="upper left")
    fig.suptitle(f"Model {MODEL_LABEL[tag]}: {feature}", y=1.02)
    fig.tight_layout()
    return fig


def shape_summary(feature, points, curves, labels=None):
    """PD and ICE spread at the given points; curves: ICE matrix over ALL test rows."""
    rows = []
    for j, p in enumerate(points):
        c = curves[:, j]
        rows.append({"feature": feature, "value": labels[j] if labels else p,
                     "pd": c.mean(), "ice_p10": np.quantile(c, 0.10),
                     "ice_p90": np.quantile(c, 0.90), "ice_std": c.std()})
    return rows


def pdp_features(tag, ranking):
    fixed = ["duration", "pdays", "month"] if tag == "A" else ["pdays", "month"]
    n_extra = 3 if tag == "A" else 4
    return fixed + [f for f in ranking if f not in fixed][:n_extra]


# ---------- 3. comparison ----------
def comparison_table(res):
    top = 10
    a, b = res["A"]["perm"].head(top), res["B"]["perm"].head(top)
    fmt = lambda r: f"{r.importance_mean:.4f} ± {r.importance_std:.4f}"
    table = pd.DataFrame({
        "rank": np.arange(1, top + 1),
        "A_feature": a["feature"].values, "A_importance": [fmt(r) for r in a.itertuples()],
        "B_feature": b["feature"].values, "B_importance": [fmt(r) for r in b.itertuples()],
    })
    auc = {t: res[t]["metrics"] for t in ("A", "B")}
    auc_str = {t: f"{m['test_auc']:.4f} [{m['test_auc_ci_low']:.4f}, {m['test_auc_ci_high']:.4f}]"
               for t, m in auc.items()}
    md = ["# Model A (with duration) vs model B (without)", "",
          "| | Model A (16 features, with duration) | Model B (15 features, without duration) |",
          "|---|---|---|",
          f"| registered as | v{res['A']['version']} @leaky | v{res['B']['version']} @champion |",
          f"| test ROC AUC [95% CI] | {auc_str['A']} | {auc_str['B']} |",
          f"| test average precision | {auc['A']['test_ap']:.4f} | {auc['B']['test_ap']:.4f} |",
          f"| train ROC AUC | {auc['A']['train_auc']:.4f} | {auc['B']['train_auc']:.4f} |",
          "", f"Permutation importance on the test set (drop in ROC AUC, mean ± std over {N_REPEATS} repeats), top {top}:",
          "", "| rank | A feature | A importance | B feature | B importance |", "|---|---|---|---|---|"]
    md += [f"| {r.rank} | {r.A_feature} | {r.A_importance} | {r.B_feature} | {r.B_importance} |"
           for r in table.itertuples()]
    table.insert(1, "A_test_auc_ci", auc_str["A"])
    table.insert(4, "B_test_auc_ci", auc_str["B"])
    return table, "\n".join(md) + "\n"


def comparison_figure(res):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), sharex=True)
    for ax, tag in zip(axes, ("A", "B")):
        df = res[tag]["perm"].iloc[::-1]
        colors = ["tab:red" if f == LEAK_FEATURE else "tab:blue" for f in df["feature"]]
        ax.barh(df["feature"], df["importance_mean"], xerr=df["importance_std"], color=colors,
                capsize=2)
        m = res[tag]["metrics"]
        ax.set_title(f"{MODEL_LABEL[tag]}\ntest AUC {m['test_auc']:.3f} "
                     f"[{m['test_auc_ci_low']:.3f}, {m['test_auc_ci_high']:.3f}]")
        ax.set_xlabel("Drop in test ROC AUC (mean ± std, 20 repeats)")
        ax.axvline(0, color="grey", linewidth=1)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Permutation importance before (A) and after (B) removing duration: same x scale")
    fig.tight_layout()
    return fig


def main():
    client = get_client()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(TEST_CSV)
    y = test[TARGET]
    rng = np.random.default_rng(RANDOM_STATE)
    ice_idx = rng.choice(len(test), size=ICE_SAMPLE, replace=False)
    res = {}

    for tag, alias in MODELS.items():
        mv = get_model_version_for_alias(alias)
        run_id = mv.run_id
        model = mlflow.sklearn.load_model(model_uri_for_alias(alias))
        feats = list(model.feature_names_in_)
        X = prepare_X(test, feats)
        metrics = client.get_run(run_id).data.metrics
        print(f"\n=== Model {tag}: {model_uri_for_alias(alias)} v{mv.version} run {run_id}")

        # 1. permutation importance
        perm, reps = compute_permutation(model, X, y)
        save_and_log(client, run_id, perm, f"{tag}_permutation_importance.csv", ART_PERM)
        save_and_log(client, run_id, plot_permutation_box(perm, reps, tag, metrics["test_auc"]),
                     f"{tag}_permutation_importance.png", ART_PERM)
        print(perm.head(5).to_string(index=False))

        # 2. PDP + ICE
        summary = []
        X_ice = X.iloc[ice_idx]
        for f in pdp_features(tag, perm["feature"].tolist()):
            if f in CATEGORICAL_FEATURES:
                grid = categorical_grid(model, f)
                labels = [grid_label(g) for g in grid]
                curves_all = ice_curves(model, X, f, grid)
                fig = plot_categorical_pdp_ice(f, labels, curves_all.mean(axis=0),
                                               ice_curves(model, X_ice, f, grid), tag)
                summary += shape_summary(f, grid, curves_all, labels)
            else:
                grid = numeric_grid(X[f], f)
                fig = plot_numeric_pdp_ice(model, X, f, grid, tag)
                pts = SUMMARY_POINTS.get(f, list(np.quantile(X[f], [0.1, 0.5, 0.9])))
                summary += shape_summary(f, pts, ice_curves(model, X, f, pts))
            save_and_log(client, run_id, fig, f"{tag}_pdp_ice_{f}.png", ART_PDP)
            print(f"  logged {ART_PDP}/{tag}_pdp_ice_{f}.png")
        summary = pd.DataFrame(summary)
        save_and_log(client, run_id, summary, f"{tag}_pdp_ice_summary.csv", ART_PDP)

        # ICE grids of every numeric feature, so the API (which has no data) uses the
        # same grids as these plots. Categorical grids come from the model's encoder.
        grids = {f: [float(v) for v in numeric_grid(X[f], f)]
                 for f in feats if f not in CATEGORICAL_FEATURES}
        client.log_dict(run_id, {"source": "test set", "grids": grids}, f"{ART_GRIDS}/ice_grids.json")

        client.set_tag(run_id, "explanations", "permutation_importance,pdp_ice")
        client.set_tag(run_id, "explanations_settings",
                       f"test set; permutation roc_auc n_repeats={N_REPEATS}; ICE {ICE_SAMPLE} rows; seed {RANDOM_STATE}")
        res[tag] = {"perm": perm, "summary": summary, "metrics": metrics, "run_id": run_id,
                    "version": mv.version}

    # 3. comparison -> B's run
    b_run = res["B"]["run_id"]
    table, md = comparison_table(res)
    save_and_log(client, b_run, table, "comparison_A_vs_B.csv", ART_CMP)
    md_path = FIGURES_DIR / "comparison_A_vs_B.md"
    md_path.write_text(md, encoding="utf-8")
    client.log_artifact(b_run, str(md_path), artifact_path=ART_CMP)
    save_and_log(client, b_run, comparison_figure(res), "comparison_permutation_importance.png", ART_CMP)

    print("\n" + md)
    pd.set_option("display.float_format", "{:.4f}".format)
    for tag in ("A", "B"):
        print(f"--- PDP/ICE shape, model {tag} (PD = mean over all {len(test)} test rows; ICE p10-p90 spread)")
        print(res[tag]["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
