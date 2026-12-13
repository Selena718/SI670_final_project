"""
run_pipeline.py
===============
Runs the whole project from the raw CSV to every table and figure.

    python run_pipeline.py            # full run
    python run_pipeline.py --quick    # small grids, for checking that it runs

Steps
-----
 1. Load + clean the raw CSV, pivot to a subgroup-year panel   (data_prep.py)
 2. Build lag features and t+2 targets, split by time          (features.py)
 3. k-means trend clusters, fit on training rows only          (clustering.py)
 4. Leakage checks                                             (leakage_checks.py)
 5. Regression: 4 models x {without, with} cluster feature,
    tuned with GridSearchCV + GroupKFold; 2 baselines          (models.py, baselines.py)
 6. Evaluation: overall, reliable rows, by subgroup, success   (evaluate.py)
 7. Classification: will obesity rise by >= 2 pp?              (models.py, evaluate.py)
 8. Feature importance                                         (interpret.py)
 9. Sensitivity: rerun without the 2020 survey year
10. Save predictions, settings and a text summary

Outputs go to results/tables and results/figures.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from src import evaluate as E  # noqa: E402
from src import interpret as I  # noqa: E402
from src import models as M  # noqa: E402
from src.baselines import baseline_predictions  # noqa: E402
from src.clustering import TrendClusterer, plot_k_selection  # noqa: E402
from src.data_prep import clean_long, load_raw, make_wide  # noqa: E402
from src.features import TRAJ_COLS, build_model_table, feature_columns, time_split  # noqa: E402
from src.leakage_checks import run_all_checks  # noqa: E402

BASELINES = ["Persistence", "Linear trend"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def banner(text: str) -> None:
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def shrink_grids(models: dict) -> dict:
    """--quick mode: keep only the first value of every grid entry."""
    return {name: (est, {k: v[:1] for k, v in grid.items()}, w)
            for name, (est, grid, w) in models.items()}


def prepare(exclude_year=None, save=True):
    """
    Steps 1-3. Returns a dict with the wide panel, train/test tables and the
    fitted clusterer.

    exclude_year: drop one survey year completely (used for the "no 2020"
    sensitivity run). Because make_wide() keeps a row for every year, the
    dropped year simply becomes missing, and lags that would use it are
    filled by the imputer + flagged by the missing indicator.
    """
    clean = clean_long(load_raw())
    if exclude_year is not None:
        clean = clean[clean["year"] != exclude_year]
        print(f"[prepare] excluded survey year {exclude_year}")
    wide = make_wide(clean)
    table = build_model_table(wide)
    train, test, test_years = time_split(table)

    # k-means: fit on TRAIN only, then label both sets (no target used).
    clusterer = TrendClusterer().fit(train)
    train["traj_cluster"] = clusterer.assign(train)
    test["traj_cluster"] = clusterer.assign(test)

    if save:
        C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        clean.to_csv(C.CLEAN_LONG_CSV, index=False)
        wide.to_csv(C.WIDE_CSV, index=False)
        table.to_csv(C.MODEL_TABLE_CSV, index=False)
    return {"wide": wide, "table": table, "train": train, "test": test,
            "test_years": test_years, "clusterer": clusterer}


def run_regression(train, test, use_cluster, quick=False, fixed_params=None):
    """
    Tune + fit every regression model on train, forecast test.

    In TARGET_MODE="change" the models learn y_change = obesity(t+2) - obesity(t)
    and we add obesity(t) back to get the forecast level. The error is the
    same number either way (level error = change error), so CV MAE on the
    change is also the CV MAE on the level.
    """
    num, cat = feature_columns(train, use_cluster)
    X_tr, X_te = train[num + cat], test[num + cat]
    target = "y_change" if C.TARGET_MODE == "change" else "y_level"
    y_tr = train[target].to_numpy()

    models = M.regression_models()
    if quick:
        models = shrink_grids(models)

    results = {}
    for name, (est, grid, uses_w) in models.items():
        t0 = time.time()
        fixed = None if fixed_params is None else fixed_params.get(name)
        pipe, params, cv_score = M.tune_and_fit(
            clone(est), grid, uses_w, X_tr, y_tr, M.cv_groups(train),
            train["weight"].to_numpy(), num, cat,
            scoring="neg_mean_absolute_error", fixed_params=fixed)
        raw = pipe.predict(X_te)
        level = raw + test["obesity_lag0"].to_numpy() if C.TARGET_MODE == "change" else raw
        results[name] = {"pipe": pipe, "params": params, "cv_mae": -cv_score, "level": level}
        cv_text = "settings reused" if fixed is not None else f"CV MAE {-cv_score:6.3f}"
        print(f"  {name:<18} {cv_text}  ({time.time() - t0:5.1f}s)  {params}")
    return results, num, cat


def run_classification(train, test, quick=False):
    """Tune + fit every classifier for y_rise; return scores and 0/1 labels on test."""
    num, cat = feature_columns(train, use_cluster=True)
    X_tr, X_te = train[num + cat], test[num + cat]
    models = M.classification_models()
    if quick:
        models = shrink_grids(models)

    results = {}
    for name, (est, grid, uses_w) in models.items():
        pipe, params, cv_score = M.tune_and_fit(
            clone(est), grid, uses_w, X_tr, train["y_rise"].to_numpy(),
            M.cv_groups(train), train["weight"].to_numpy(), num, cat,
            scoring="average_precision")
        score = pipe.predict_proba(X_te)[:, 1]          # probability of "rise"
        results[name] = {"pipe": pipe, "params": params, "cv_pr_auc": cv_score,
                         "score": score, "label": (score >= 0.5).astype(int)}
        print(f"  {name:<20} CV PR-AUC {cv_score:5.3f}  {params}")
    return results, cat


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(quick=False):
    for d in (C.FIG_DIR, C.TABLE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    start = time.time()
    summary = []          # lines for results/summary.txt
    if not M.HAS_LIGHTGBM:
        print("NOTE: lightgbm not installed -> using sklearn HistGradientBoosting "
              "for 'Gradient boosting'. `pip install lightgbm` to use LightGBM.")

    # ---- 1-3. data, features, clusters --------------------------------------
    banner("1-3. Data preparation, features, time split, clustering")
    data = prepare()
    train, test, wide, table = data["train"], data["test"], data["wide"], data["table"]
    clusterer = data["clusterer"]
    clusterer.plot_centers(train, C.FIG_DIR / "cluster_trend_shapes.png")
    plot_k_selection(clusterer.k_scores, clusterer.k, C.FIG_DIR / "kmeans_elbow_silhouette.png")
    clusterer.k_scores.to_csv(C.TABLE_DIR / "kmeans_k_selection.csv", index=False)
    clusterer.centers_table().to_csv(C.TABLE_DIR / "kmeans_centers.csv")
    summary.append(f"Train rows {len(train):,} | test rows {len(test):,} | "
                   f"test target years {data['test_years']} | k-means k={clusterer.k}")

    # ---- 4. leakage checks --------------------------------------------------
    banner("4. Leakage checks")
    num_all, cat_all = feature_columns(train, use_cluster=True)
    run_all_checks(table, wide, train, test, num_all, cat_all, cluster_input_cols=TRAJ_COLS)

    # ---- 5. regression ----------------------------------------------------
    banner("5. Regression: forecast obesity (%) at t+2")
    base = baseline_predictions(test)
    preds = {b: base[b]["level"] for b in BASELINES}
    reg_runs = {}
    for use_cluster in (False, True):
        tag = " + clusters" if use_cluster else ""
        print(f"\n-- feature set: {'with' if use_cluster else 'without'} trend-cluster feature --")
        res, num, cat = run_regression(train, test, use_cluster, quick)
        for name, r in res.items():
            preds[name + tag] = r["level"]
            reg_runs[name + tag] = {**r, "num": num, "cat": cat, "base_name": name,
                                    "use_cluster": use_cluster}

    model_names = [m for m in preds if m not in BASELINES]
    # Pick the "best model" by CROSS-VALIDATION error, not by test error.
    # Choosing by test error would be a quiet form of leakage (we would be
    # tuning to the test set).
    best = min(model_names, key=lambda m: reg_runs[m]["cv_mae"])
    print(f"\nBest model by CV MAE: {best}")

    # ---- 6. evaluation ------------------------------------------------------
    banner("6. Evaluation on the test years")
    overall = E.overall_regression_table(test, preds)
    overall.to_csv(C.TABLE_DIR / "regression_overall.csv", index=False)
    print(overall[overall["subset"] == "all"].sort_values("MAE").round(3).to_string(index=False))

    by_cat = E.mae_by_group(test, preds, "strat_cat")
    by_cat.to_csv(C.TABLE_DIR / "regression_mae_by_category.csv")
    for cat_name in C.SUCCESS_CATEGORIES:
        sub = test[test["strat_cat"] == cat_name]
        if len(sub):
            idx = sub.index.to_numpy()
            by_val = E.mae_by_group(sub, {k: v[idx] for k, v in preds.items()}, "strat_val")
            fname = cat_name.lower().replace("/", "_")
            by_val.to_csv(C.TABLE_DIR / f"regression_mae_by_{fname}.csv")

    success = E.success_check(test, preds, model_names)
    success.to_csv(C.TABLE_DIR / "success_check.csv", index=False)
    print("\nSuccess rule (improvement over the better baseline; need >= "
          f"{C.SUCCESS_IMPROVEMENT:.0%} in every scope):")
    print(success.round(3).to_string(index=False))

    # Cluster ablation: does the cluster label help each model?
    ablation = []
    for name in M.regression_models():
        a = E.regression_metrics(test["y_level"], preds[name])["MAE"]
        b = E.regression_metrics(test["y_level"], preds[name + " + clusters"])["MAE"]
        ablation.append({"model": name, "MAE_without_clusters": a,
                         "MAE_with_clusters": b, "difference": b - a})
    ablation = pd.DataFrame(ablation)
    ablation.to_csv(C.TABLE_DIR / "cluster_ablation.csv", index=False)
    print("\nCluster feature ablation (negative difference = clusters helped):")
    print(ablation.round(3).to_string(index=False))

    E.plot_mae_bars(overall, C.FIG_DIR / "regression_mae_all_models.png",
                    "Test MAE: models vs. baselines")
    E.plot_mae_by_category(by_cat, BASELINES + [best], C.FIG_DIR / "regression_mae_by_category.png")
    E.plot_pred_vs_actual(test, preds[best], best, C.FIG_DIR / "pred_vs_actual_best.png")

    best_row = overall[(overall["model"] == best) & (overall["subset"] == "all")].iloc[0]
    base_rows = overall[(overall["model"].isin(BASELINES)) & (overall["subset"] == "all")]
    summary.append(f"Best model (by CV): {best} | test MAE {best_row['MAE']:.3f} pp | "
                   + " | ".join(f"{r.model} MAE {r.MAE:.3f}" for r in base_rows.itertuples()))
    summary.append(f"Success rule met by: {list(success.loc[success['success'], 'model']) or 'no model'}")

    # ---- 7. classification ---------------------------------------------------
    banner(f"7. Classification: will obesity rise by >= {C.RISE_THRESHOLD_PP:g} pp?")
    clf, clf_cat = run_classification(train, test, quick)
    y_rise = test["y_rise"].to_numpy()
    clf_rows, scores = [], {}
    for b in BASELINES:
        clf_rows.append({"model": b, **E.classification_metrics(
            y_rise, base[b]["rise_score"], base[b]["rise_label"])})
        scores[b] = base[b]["rise_score"]
    for name, r in clf.items():
        clf_rows.append({"model": name, **E.classification_metrics(y_rise, r["score"], r["label"])})
        scores[name] = r["score"]
    clf_table = pd.DataFrame(clf_rows)
    clf_table.to_csv(C.TABLE_DIR / "classification_metrics.csv", index=False)
    print(clf_table.round(3).to_string(index=False))
    E.plot_pr_curves(y_rise, scores, C.FIG_DIR / "classification_pr_curves.png")
    best_clf = clf_table[~clf_table["model"].isin(BASELINES)].sort_values("PR_AUC").iloc[-1]
    summary.append(f"Best classifier: {best_clf['model']} | PR-AUC {best_clf['PR_AUC']:.3f} "
                   f"(random guess {best_clf['positive_rate']:.3f}) | F1 {best_clf['F1']:.3f}")

    # ---- 8. feature importance ---------------------------------------------
    banner("8. Feature importance (remember: importance is not causation)")
    grouped = {}
    for name in ["Ridge + clusters", "Random forest + clusters", "Gradient boosting + clusters"]:
        run = reg_runs[name]
        tab = I.importance_table(run["pipe"], run["cat"])
        if tab.empty:
            print(f"  {name}: no built-in importance, skipped")
            continue
        fname = name.lower().replace(" + ", "_").replace(" ", "_")
        tab.to_csv(C.TABLE_DIR / f"importance_{fname}.csv", index=False)
        I.plot_top(tab, f"Top inputs: {name}", C.FIG_DIR / f"importance_{fname}.png")
        grouped[name.replace(" + clusters", "")] = I.grouped_importance(tab)
        print(f"  {name}: top grouped features ->",
              ", ".join(grouped[name.replace(' + clusters', '')]["feature"].head(5)))
    if grouped:
        I.plot_grouped(grouped, C.FIG_DIR / "importance_grouped_comparison.png")
        pd.concat({k: v.set_index("feature") for k, v in grouped.items()}, axis=1) \
          .to_csv(C.TABLE_DIR / "importance_grouped.csv")

    # ---- 9. sensitivity: no 2020 -------------------------------------------
    banner(f"9. Sensitivity: rerun without the {C.COVID_YEAR} survey year")
    alt = prepare(exclude_year=C.COVID_YEAR, save=False)
    alt_preds = {b: v["level"] for b, v in baseline_predictions(alt["test"]).items()}
    for use_cluster in (False, True):
        tag = " + clusters" if use_cluster else ""
        fixed = {r["base_name"]: r["params"] for r in reg_runs.values()
                 if r["use_cluster"] == use_cluster}
        res, _, _ = run_regression(alt["train"], alt["test"], use_cluster, quick, fixed_params=fixed)
        for name, r in res.items():
            alt_preds[name + tag] = r["level"]
    alt_overall = E.overall_regression_table(alt["test"], alt_preds)
    sens = (overall[overall["subset"] == "all"].set_index("model")[["MAE"]]
            .join(alt_overall[alt_overall["subset"] == "all"].set_index("model")[["MAE"]],
                  rsuffix=f"_without_{C.COVID_YEAR}"))
    sens.to_csv(C.TABLE_DIR / "sensitivity_no_2020.csv")
    print(sens.round(3).to_string())

    # ---- 10. save everything else ----------------------------------------
    pred_df = test[["subgroup_id", "state", "strat_cat", "strat_val", "year",
                    "target_year", "obesity_lag0", "y_level", "y_rise",
                    "target_ci_width", "traj_cluster"]].copy()
    for name, p in preds.items():
        pred_df[f"pred_{name}"] = p
    for name, r in clf.items():
        pred_df[f"prob_rise_{name}"] = r["score"]
    pred_df.to_csv(C.TABLE_DIR / "test_predictions.csv", index=False)

    settings = {
        "regression_best_params": {m: r["params"] for m, r in reg_runs.items()},
        "regression_cv_mae": {m: r["cv_mae"] for m, r in reg_runs.items()},
        "classification_best_params": {m: r["params"] for m, r in clf.items()},
        "kmeans_k": clusterer.k,
        "target_mode": C.TARGET_MODE,
        "cv_group_by": C.CV_GROUP_BY,
        "lightgbm_used": M.HAS_LIGHTGBM,
    }
    with open(C.TABLE_DIR / "best_settings.json", "w") as f:
        json.dump(settings, f, indent=2, default=str)

    summary.append(f"Total run time: {(time.time() - start) / 60:.1f} min")
    (C.RESULTS_DIR / "summary.txt").write_text("\n".join(summary) + "\n")
    banner("Done. Summary")
    print("\n".join(summary))
    print(f"\nTables:  {C.TABLE_DIR}\nFigures: {C.FIG_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true",
                        help="use tiny grids to check that everything runs")
    main(quick=parser.parse_args().quick)
