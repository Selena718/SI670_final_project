"""
leakage_checks.py  (owner: Ruoyu Shao)
======================================
Automatic tests that our features never "see the future".

What is data leakage?
    Leakage = information from the answer sneaks into the inputs. The model
    then looks great in testing but would fail in real use, because in real
    life that information does not exist yet. The final-report rubric says
    points are taken off for leakage, so we test for it every run.

Each check raises an AssertionError with a clear message if it fails.
run_pipeline.py calls run_all_checks() after building the features.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from src.features import OB, TRAJ_COLS  # noqa: E402


def check_lags_match_source(table: pd.DataFrame, wide: pd.DataFrame,
                            n_samples: int = 300) -> None:
    """
    Pick random rows and look the values up again in the wide panel by hand:
        obesity_lag{L} must equal obesity in year t-L   (past)
        y_level        must equal obesity in year t+2   (future target)
    If shift() had been applied in the wrong direction, or rows were not
    sorted by year, this check would catch it.
    """
    lookup = wide.set_index(["subgroup_id", "year"])[OB]
    sample = table.sample(min(n_samples, len(table)), random_state=C.RANDOM_STATE)

    for _, row in sample.iterrows():
        sid, t = row["subgroup_id"], int(row["year"])
        for lag in C.LAGS:
            expected = lookup.get((sid, t - lag), np.nan)
            got = row[f"obesity_lag{lag}"]
            assert (np.isnan(expected) and np.isnan(got)) or np.isclose(expected, got), \
                f"obesity_lag{lag} wrong for {sid}, t={t}: got {got}, expected {expected}"
        expected_y = lookup.get((sid, t + C.HORIZON), np.nan)
        assert np.isclose(expected_y, row["y_level"]), \
            f"target wrong for {sid}, t={t}: got {row['y_level']}, expected {expected_y}"
    print(f"[leakage] OK  lags and targets match the source data ({len(sample)} rows checked)")


def check_feature_names(numeric_cols: list, categorical_cols: list) -> None:
    """No model input may be a target or describe the target year."""
    bad = [c for c in numeric_cols + categorical_cols
           if c.startswith("y_") or c.startswith("target_") or c == "weight"]
    assert not bad, f"Target information used as a feature: {bad}"
    print("[leakage] OK  no target columns among the features")


def check_time_split(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """
    Every training label must be known when the first test forecast is made.
    The first test forecast is made in year (first test target year - HORIZON).
    """
    first_test_origin = test["target_year"].min() - C.HORIZON
    assert train["target_year"].max() <= first_test_origin, (
        f"Training labels go up to {train['target_year'].max()}, but the first test "
        f"forecast is made in {first_test_origin}.")
    # No row may be in both sets.
    key = ["subgroup_id", "year"]
    overlap = train[key].merge(test[key], on=key)
    assert overlap.empty, f"{len(overlap)} rows are in both train and test"
    print(f"[leakage] OK  train labels end in {int(train['target_year'].max())}, "
          f"test forecasts start in {int(first_test_origin)}")


def check_cluster_inputs(cluster_input_cols: list) -> None:
    """
    Professor's feedback #2: the clustering must NOT use the target.
    The only allowed inputs are the obesity values from t-4 to t.
    """
    extra = set(cluster_input_cols) - set(TRAJ_COLS)
    assert not extra, f"k-means uses columns outside the t-4..t window: {extra}"
    print("[leakage] OK  k-means only uses obesity from years t-4..t (no target)")


def run_all_checks(table, wide, train, test, numeric_cols, categorical_cols,
                   cluster_input_cols) -> None:
    check_lags_match_source(table, wide)
    check_feature_names(numeric_cols, categorical_cols)
    check_time_split(train, test)
    check_cluster_inputs(cluster_input_cols)
