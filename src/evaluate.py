"""
evaluate.py  (owner: Yiting Wen)
================================
Metrics, results by subgroup, the success rule, and result figures.

Regression metrics (in percentage points, "pp"):
    MAE   mean absolute error: on average, how far off is the forecast?
          MAE = 0.9 means "off by 0.9 pp on average".
    RMSE  root mean squared error: like MAE but punishes big misses more.
    wMAE  MAE weighted by sample size: errors on big, reliable groups count
          more than errors on tiny, noisy groups.

Classification metrics for "rises by >= 2 pp" (minority class, ~29%):
    PR-AUC     area under the precision-recall curve. Good for imbalanced classes.
               A model that guesses at random scores about the positive rate,
               so always compare it to that number.
    F1         balance of precision and recall at the 0.5 cut-off
               (baselines use their own rule: forecast change >= 2 pp).
    precision  of the rows we flag as "rise", how many really rise?
    recall     of the rows that really rise, how many did we flag?
    (We do not use accuracy: predicting "no rise" for everyone would score
     high accuracy and be useless.)
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_recall_curve, precision_score,
                             recall_score)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Metric functions
# ---------------------------------------------------------------------------
def regression_metrics(y_true, y_pred, weight=None) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    out = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "n_rows": len(y_true),
    }
    if weight is not None:
        out["wMAE"] = mean_absolute_error(y_true, y_pred, sample_weight=weight)
    return out


def classification_metrics(y_true, score, label) -> dict:
    y_true = np.asarray(y_true, int)
    return {
        "PR_AUC": average_precision_score(y_true, score),
        "F1": f1_score(y_true, label, zero_division=0),
        "precision": precision_score(y_true, label, zero_division=0),
        "recall": recall_score(y_true, label, zero_division=0),
        "positive_rate": y_true.mean(),   # = PR-AUC of a random guess
        "n_rows": len(y_true),
    }


# ---------------------------------------------------------------------------
# 2. Tables
# ---------------------------------------------------------------------------
def overall_regression_table(test: pd.DataFrame, preds: dict) -> pd.DataFrame:
    """
    One row per model (and baseline). Computed on
        all   = every test row
        reliable = test rows whose target CI is at most RELIABLE_CI_WIDTH wide
    (Proposal challenge 2: report reliable rows separately.)
    """
    reliable = (test["target_ci_width"] <= C.RELIABLE_CI_WIDTH).to_numpy()
    rows = []
    for name, p in preds.items():
        for subset, mask in [("all", np.ones(len(test), bool)), ("reliable", reliable)]:
            m = regression_metrics(test.loc[mask, "y_level"], p[mask],
                                   test.loc[mask, "weight"])
            rows.append({"model": name, "subset": subset, **m})
    return pd.DataFrame(rows)


def mae_by_group(test: pd.DataFrame, preds: dict, group_col: str) -> pd.DataFrame:
    """
    MAE for every model inside each group, e.g. group_col="strat_cat" gives
    one MAE per subgroup category (Age, Income, ...). Wide format:
    rows = groups, columns = models.
    """
    out = {}
    for name, p in preds.items():
        err = (test["y_level"] - p).abs()
        out[name] = err.groupby(test[group_col]).mean()
    table = pd.DataFrame(out)
    table["n_rows"] = test.groupby(group_col).size()
    return table


# ---------------------------------------------------------------------------
# 3. Success rule from the proposal
# ---------------------------------------------------------------------------
def success_check(test: pd.DataFrame, preds: dict, model_names: list) -> pd.DataFrame:
    """
    "Success means at least one model beats two simple baselines (last value
    and a straight-line trend) by 10% or more in test MAE, overall and within
    income and race/ethnicity groups."

    For each ML model we compute, in each scope (overall, Income,
    Race/Ethnicity):
        improvement = 1 - MAE_model / MAE_of_the_better_baseline
    The model passes a scope if improvement >= SUCCESS_IMPROVEMENT (10%).
    It passes overall if it passes every scope.
    """
    scopes = [("overall", np.ones(len(test), bool))]
    for cat in C.SUCCESS_CATEGORIES:
        scopes.append((cat, (test["strat_cat"] == cat).to_numpy()))

    rows = []
    for model in model_names:
        row = {"model": model}
        passes = []
        for scope, mask in scopes:
            if mask.sum() == 0:
                continue
            y = test.loc[mask, "y_level"]
            mae_model = mean_absolute_error(y, preds[model][mask])
            mae_base = min(mean_absolute_error(y, preds["Persistence"][mask]),
                           mean_absolute_error(y, preds["Linear trend"][mask]))
            imp = 1 - mae_model / mae_base
            row[f"improvement_{scope}"] = imp
            passes.append(imp >= C.SUCCESS_IMPROVEMENT)
        row["success"] = all(passes)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Figures
# ---------------------------------------------------------------------------
BASELINE_COLOR = "#9A9A9A"
MODEL_COLOR = "#4C72B0"


def plot_mae_bars(overall: pd.DataFrame, path: Path, title: str) -> None:
    """Test MAE per model (all rows), baselines in gray. Main results figure."""
    d = overall[overall["subset"] == "all"].sort_values("MAE")
    colors = [BASELINE_COLOR if m in ("Persistence", "Linear trend") else MODEL_COLOR
              for m in d["model"]]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(d) + 1.5))
    ax.barh(d["model"], d["MAE"], color=colors)
    for y, v in enumerate(d["MAE"]):
        ax.text(v, y, f" {v:.2f}", va="center", fontsize=9)
    ax.invert_yaxis()                      # best (lowest MAE) on top
    ax.set_xlabel("Test MAE (percentage points, lower is better)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_mae_by_category(by_cat: pd.DataFrame, models: list, path: Path) -> None:
    """Grouped bars: MAE per subgroup category for the chosen models."""
    d = by_cat[models]
    x = np.arange(len(d))
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, m in enumerate(models):
        color = BASELINE_COLOR if m in ("Persistence", "Linear trend") else None
        ax.bar(x + i * width, d[m], width, label=m, color=color,
               alpha=0.6 if m == "Linear trend" else 1)
    ax.set_xticks(x + width * (len(models) - 1) / 2, d.index, rotation=15)
    ax.set_ylabel("Test MAE (pp)")
    ax.set_title("Forecast error by subgroup category")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_pred_vs_actual(test: pd.DataFrame, pred: np.ndarray, model: str, path: Path) -> None:
    """Scatter of forecast vs. what really happened. Points on the line = perfect."""
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(test["y_level"], pred, s=6, alpha=0.4)
    lo, hi = test["y_level"].min(), test["y_level"].max()
    ax.plot([lo, hi], [lo, hi], color="black", linewidth=1)
    ax.set_xlabel("Actual obesity at t+2 (%)")
    ax.set_ylabel("Forecast (%)")
    ax.set_title(f"{model}: forecast vs. actual (test)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_pr_curves(y_true, scores: dict, path: Path) -> None:
    """Precision-recall curve for each classifier and baseline."""
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, s in scores.items():
        # A score that is the same for every row (persistence predicts a
        # change of 0 everywhere) cannot rank rows, so it has no real curve;
        # sklearn would draw a misleading straight line. Its PR-AUC equals
        # the positive rate and is still reported in classification_metrics.csv.
        if np.ptp(s) == 0:
            continue
        prec, rec, _ = precision_recall_curve(y_true, s)
        ap = average_precision_score(y_true, s)
        style = "--" if name in ("Persistence", "Linear trend") else "-"
        ax.plot(rec, prec, style, label=f"{name} (PR-AUC {ap:.2f})")
    ax.axhline(np.mean(y_true), color="gray", linewidth=0.8,
               label=f"random guess ({np.mean(y_true):.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Predicting a rise of >= {C.RISE_THRESHOLD_PP:g} pp (test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
