"""
interpret.py  (owner: Xinyi Luo)
================================
Which inputs matter most? (Methods section of the proposal + professor's
feedback #1: "do an exploration of feature importance".)

Two views, from two model families, so we can compare them:

1. Ridge coefficients.
   The direction and magnitude of associations within the model. All numeric inputs are standardized. 
   A coefficient represents the predicted change in percentage points for a one-standard-deviation increase,
   holding other inputs fixed. Bigger absolute value = bigger effect inside the model.
   For one-hot columns, the coefficient compares that category with the others.

2. Tree feature importances (random forest, gradient boosting).
   How much each input reduced the error across all splits in all trees.
   Always positive; says HOW MUCH a feature is used, not in which direction.

One-hot encoding splits a categorical feature into many columns
(state -> 54 columns). To ask "how important is state as a whole?" we add
up the importances of its columns ("grouped" importance).

IMPORTANT for the report: importance is NOT causation.
    A feature can be important because it is correlated with the true cause,
    or because it marks a group with a different trend. For example, if
    "Income: Less than $15,000" has high importance, that means the model
    uses income group to forecast; it does not show that income itself
    causes obesity to change.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C


def _base_feature(name: str, categorical_cols: list) -> str:
    """
    Map a column name created by the preprocessor back to the original input.
        "num__obesity_lag0"                  -> "obesity_lag0"
        "num__missingindicator_obesity_lag4" -> "obesity_lag4"   (its missing flag)
        "cat__state_OH"                      -> "state"
        "cat__strat_val_Less than $15,000"   -> "strat_val"
    """
    if name.startswith("num__"):
        return name[len("num__"):].replace("missingindicator_", "")
    for c in sorted(categorical_cols, key=len, reverse=True):   # longest first
        if name.startswith(f"cat__{c}_"):
            return c
    return name


def _pretty(name: str) -> str:
    """Shorter labels for plots: drop the 'num__' / 'cat__' prefixes."""
    return name.replace("num__", "").replace("cat__", "").replace("missingindicator_", "missing: ")


def importance_table(pipeline, categorical_cols: list) -> pd.DataFrame:
    """
    One row per encoded column with its importance (trees) or coefficient
    (Ridge / logistic), plus the original feature it belongs to.
    """
    names = pipeline.named_steps["prep"].get_feature_names_out()
    model = pipeline.named_steps["model"]

    if hasattr(model, "coef_"):                      # Ridge, LogisticRegression
        values = np.ravel(model.coef_)
        kind = "coefficient"
    elif hasattr(model, "feature_importances_"):     # RandomForest, LightGBM
        values = np.asarray(model.feature_importances_, float)
        values = values / values.sum()               # make them sum to 1
        kind = "importance"
    else:                                            # kNN / HistGradientBoosting
        return pd.DataFrame()                        # have no built-in importance

    df = pd.DataFrame({"column": names, "value": values, "kind": kind})
    df["feature"] = [_base_feature(n, categorical_cols) for n in names]
    df["abs_value"] = df["value"].abs()
    return df.sort_values("abs_value", ascending=False).reset_index(drop=True)


def grouped_importance(table: pd.DataFrame) -> pd.DataFrame:
    """
    Add up |value| of all columns that come from the same original feature.

    For Ridge, a categorical feature with many levels (state has ~54 one-hot columns) 
    may receive larger totals simply because they have more columns. 
    The n_columns field shows how many columns were added up.
    Comparatively, tree importances are less affected, which is one reason we compare the two model families side by side.
    """
    g = table.groupby("feature")["abs_value"].agg(["sum", "size"])
    out = pd.DataFrame({"feature": g.index,
                        "share_of_total": g["sum"] / g["sum"].sum(),
                        "n_columns": g["size"]})
    return out.sort_values("share_of_total", ascending=False).reset_index(drop=True)


def plot_top(table: pd.DataFrame, title: str, path: Path, top: int = 20) -> None:
    """Horizontal bars of the top encoded columns. Coefficients keep their sign."""
    if table.empty:
        return
    d = table.head(top).iloc[::-1]                    # biggest at the top
    signed = d["kind"].iloc[0] == "coefficient"
    colors = ["#C44E52" if v < 0 else "#4C72B0" for v in d["value"]] if signed else "#4C72B0"
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(d) + 1.5))
    ax.barh([_pretty(n) for n in d["column"]], d["value"], color=colors)
    ax.set_xlabel("Coefficient (standardized)" if signed else "Share of total importance")
    ax.set_title(title)
    if signed:
        ax.axvline(0, color="black", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_grouped(grouped: dict, path: Path) -> None:
    """
    Side-by-side grouped importance for several models, so the report can
    say e.g. "both Ridge and the random forest rely most on recent obesity
    and on subgroup type".
    """
    d = pd.DataFrame({m: g.set_index("feature")["share_of_total"] for m, g in grouped.items()})
    d = d.fillna(0)
    d = d.loc[d.mean(axis=1).sort_values().index].tail(15)   # top 15 by average
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(d) + 1.5))
    y = np.arange(len(d))
    h = 0.8 / d.shape[1]
    for i, m in enumerate(d.columns):
        ax.barh(y + i * h, d[m], h, label=m)
    ax.set_yticks(y + h * (d.shape[1] - 1) / 2, d.index)
    ax.set_xlabel("Share of total |coefficient| or importance")
    ax.set_title("Which inputs each model relies on (grouped)\n"
                 "Importance shows use by the model, not cause")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
