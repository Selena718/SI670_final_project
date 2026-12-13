"""
features.py  (owner: Ruoyu Shao)
================================
Step 2 of the pipeline: build the modeling table (features + targets) and
split it by time.

The forecasting setup in one picture
------------------------------------
For each subgroup and each "forecast year" t, we use information available through
that year to predict obesity in t+2.

      t-4    t-3    t-2    t-1     t   |  t+1   t+2
      [------- features (known) ------]  |        [target]
                                         ^ "today"

    Example row:  subgroup = OH|Income|Less than $15,000,  t = 2019
        features:  obesity in 2015, 2017, 2019; slope 2015-2019;
                   diet/activity in 2019; CI width in 2019; state, region, ...
        target:    obesity in 2021

Everything in a feature column comes from year t or earlier.
Everything in a target column (names start with "y_") comes from year t+2.
leakage_checks.py tests both rules.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

OB = C.QUESTION_NAMES.get(C.TARGET_QID, "q_" + C.TARGET_QID)   # "obesity"
OW = C.QUESTION_NAMES.get("Q037", "overweight")                 # "overweight"

# Categorical features (text). They get one-hot encoded in models.py.
#   state      the state / territory (e.g. "OH")
#   region     census region (e.g. "Midwest")
#   strat_cat  subgroup TYPE   (e.g. "Income")      <- "subgroup type" in proposal
#   strat_val  subgroup LEVEL  (e.g. "Less than $15,000")
CATEGORICAL_FEATURES = ["state", "region", "strat_cat", "strat_val"]

# The obesity "trajectory window" t-4 ... t, one column per year.
# Used for (a) the slope feature, (b) the linear-trend baseline and
# (c) k-means clustering. None of these columns includes year t+2.
TRAJ_COLS = [f"traj_tminus{k}" for k in (4, 3, 2, 1)] + ["traj_t"]


def _slope_from_window(window: np.ndarray, min_points: int = 3) -> np.ndarray:
    """
    Calculate the obesity trend in percentage points per year for each row.

    `window` has one row per observation and one column per year
    (t-4, t-3, t-2, t-1, t). Missing years (NaN) are skipped. If a row has
    fewer than `min_points` real values, its slope is NaN (not enough history).

    This is the usual "line of best fit" slope:
        slope = sum((x - x_mean) * (y - y_mean)) / sum((x - x_mean)^2)
    It is computed only over the years that are present.
    """
    x = np.arange(-(window.shape[1] - 1), 1, dtype=float)       # [-4, -3, -2, -1, 0]
    present = ~np.isnan(window)
    n = present.sum(axis=1)

    xs = np.where(present, x, np.nan)                            # x only where y exists
    # Rows with no data at all give "mean of empty slice" warnings; their
    # slope is set to NaN below anyway, so we silence the warning.
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        x_mean = np.nanmean(xs, axis=1, keepdims=True)
        y_mean = np.nanmean(window, axis=1, keepdims=True)
        num = np.nansum((xs - x_mean) * (window - y_mean), axis=1)
        den = np.nansum((xs - x_mean) ** 2, axis=1)
        slope = num / den
    slope[n < min_points] = np.nan
    return slope


def build_model_table(wide: pd.DataFrame) -> pd.DataFrame:
    """
    Build one modeling row per subgroup and forecast year.

    Keep only rows with observed obesity rates in both year t and year t+2,
    so the baselines and models can be evaluated against the same targets.

    Every row = one (subgroup, forecast year t) pair that has
        * an observed obesity value in year t   (needed for every baseline)
        * an observed obesity value in year t+2 (the target)
    """
    df = wide.sort_values(["subgroup_id", "year"]).copy()
    g = df.groupby("subgroup_id", sort=False)

    # Because make_wide() gave every subgroup a row for EVERY year,
    # shift(k) inside a subgroup means "k years earlier" and shift(-k) means
    # "k years later".
    out = df[["subgroup_id", "state", "region", "strat_cat", "strat_val", "year"]].copy()

    # --- obesity lags: t, t-2, t-4 ---------------------------------------
    for lag in C.LAGS:
        out[f"obesity_lag{lag}"] = g[OB].shift(lag)

    # --- full yearly obesity window t-4..t (for slope, baseline, clusters) ---
    for k, col in zip((4, 3, 2, 1, 0), TRAJ_COLS):
        out[col] = g[OB].shift(k)

    # --- recent slope of obesity over t-4..t (pp per year) ---------------
    out["obesity_slope"] = _slope_from_window(out[TRAJ_COLS].to_numpy(dtype=float))

    # --- overweight at t and t-2 -------------------------------------------
    if OW in df.columns:
        out["overweight_lag0"] = g[OW].shift(0)
        out["overweight_lag2"] = g[OW].shift(2)

    # --- diet / activity at t (already forward-filled from t-1 if needed) --
    behaviour_vars = [c for c in df.columns
                      if c not in {OB, OW, "obesity_ci_width", "obesity_n",
                                   "subgroup_id", "state", "region", "strat_cat",
                                   "strat_val", "year"}]
    for v in behaviour_vars:
        out[f"{v}_t"] = df[v]

    # --- reliability of the year-t estimate --------------------------------
    out["ci_width_t"] = df["obesity_ci_width"]          # wide CI = noisy number
    out["log_n_t"] = np.log1p(df["obesity_n"])          # log of sample size

    # ======================= TARGETS (year t+2) ==========================
    # Names start with "y_" or "target_" so that no code can mistake them
    # for features (leakage_checks.py enforces this).
    out["target_year"] = out["year"] + C.HORIZON
    out["y_level"] = g[OB].shift(-C.HORIZON)                     # obesity % at t+2
    out["y_change"] = out["y_level"] - out["obesity_lag0"]       # change in pp
    out["y_rise"] = (out["y_change"] >= C.RISE_THRESHOLD_PP).astype(int)

    # Information ABOUT the target year. Used only to weight and to slice the
    # evaluation (e.g. "reliable rows"), never as model inputs.
    out["target_n"] = g["obesity_n"].shift(-C.HORIZON)
    out["target_ci_width"] = g["obesity_ci_width"].shift(-C.HORIZON)

    # Keep rows where both "today" and the target are observed.
    out = out.dropna(subset=["obesity_lag0", "y_level"]).reset_index(drop=True)

    # Sample weight: bigger samples give more trustworthy numbers, so they
    # count more. (Inverse variance of a proportion is proportional to n.)
    # If n is missing we use the median so the row is not dropped.
    out["weight"] = out["target_n"].fillna(out["target_n"].median())
    out["weight"] = out["weight"] / out["weight"].mean()

    print(f"[build_model_table] {len(out):,} rows | forecast years "
          f"{out['year'].min()}-{out['year'].max()} | target years "
          f"{out['target_year'].min()}-{out['target_year'].max()} | "
          f"rise rate {out['y_rise'].mean():.1%}")
    return out


def numeric_feature_columns(table: pd.DataFrame) -> list:
    """
    Select numeric inputs using their column names.

    Include obesity and overweight lags, the obesity trend, behavior measures,
    confidence interval width, and sample size. The raw trajectory is used to
    calculate the trend, build the trend baseline, and perform clustering.
    """
    cols = [c for c in table.columns
            if (c.startswith("obesity_lag") or c.startswith("overweight_lag")
                or c == "obesity_slope" or c.endswith("_t"))]
    # "traj_t" also ends with "_t" but is part of the window, so remove it.
    return [c for c in cols if not c.startswith("traj_")]


def feature_columns(table: pd.DataFrame, use_cluster: bool) -> tuple:
    """Return (numeric_cols, categorical_cols) for the chosen feature set."""
    cats = list(CATEGORICAL_FEATURES)
    if use_cluster:
        cats.append("traj_cluster")
    return numeric_feature_columns(table), cats


def time_split(table: pd.DataFrame):
    """
    Split by TIME, never at random.

    Test  = the last N_TEST_TARGET_YEARS target years in the data.
    Train = target years <= (first test year - HORIZON).
    A forecast for test year T is made in year T-2. We only know outcomes up to year T-2. 
    So training labels must be from year T-2 or earlier. 
    Example with data ending in 2024:
        test targets 2023, 2024  -> forecasts made in 2021, 2022
        train targets <= 2021
    A random split would put 2019 and 2021 of the same subgroup on both
    sides, and the model would "recognize" the subgroup instead of forecasting.
    """
    last = int(table["target_year"].max())
    test_years = list(range(last - C.N_TEST_TARGET_YEARS + 1, last + 1))
    train_max = min(test_years) - C.HORIZON

    train = table[table["target_year"] <= train_max].reset_index(drop=True)
    test = table[table["target_year"].isin(test_years)].reset_index(drop=True)

    print(f"[time_split] train: target years {int(train['target_year'].min())}-{train_max} "
          f"({len(train):,} rows) | test: target years {test_years} ({len(test):,} rows)")
    return train, test, test_years


if __name__ == "__main__":
    wide = pd.read_csv(C.WIDE_CSV)
    table = build_model_table(wide)
    table.to_csv(C.MODEL_TABLE_CSV, index=False)
    time_split(table)
