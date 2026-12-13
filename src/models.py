"""
models.py  (owners: Yiting Wen - Ridge/logistic & kNN;  Xinyi Luo - trees & tuning)
===================================================================================
The supervised models, their hyperparameter grids, and the tuning code.

Three model families (course requirement: at least three, ideally from
different families):

    family          regression                  classification
    -------------   -------------------------   ---------------------------
    linear          Ridge regression            Logistic regression
    instance-based  k-nearest neighbors         k-nearest neighbors
    tree-based      Random forest               Random forest
    tree-based      Gradient boosting           Gradient boosting
                    (LightGBM if installed, otherwise sklearn's
                     HistGradientBoosting, which is very similar)

Every model is wrapped in the SAME preprocessing pipeline, so differences in
results come from the model, not from different data handling.

Tuning (what we learned in class): GridSearchCV + 5-fold cross-validation
on the TRAINING set only. The folds are GroupKFold folds: all rows of one
state (or one subgroup, see CV_GROUP_BY in config.py) stay in the same fold.
That way the validation fold contains places the model has not seen, so
the CV score is not inflated by "remembering" a subgroup.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

# LightGBM is optional. If it is not installed, we use sklearn's
# HistGradientBoosting instead (same idea: boosted trees on binned features).
try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False


# ---------------------------------------------------------------------------
# 1. Preprocessing (shared by every model)
# ---------------------------------------------------------------------------
def make_preprocessor(numeric_cols: list, categorical_cols: list) -> ColumnTransformer:
    """
    Numeric columns:
      * SimpleImputer(median, add_indicator=True)
          - fills a missing value with the column's TRAINING median
          - AND adds a 0/1 column "was this missing?" (the masking indicator
            from the proposal), so the model can learn that a missing
            value itself carries information (e.g. a small, suppressed group)
      * StandardScaler: mean 0, standard deviation 1. Ridge and kNN need
        this (kNN measures distances; Ridge penalizes coefficient size).
        Trees do not need it but it does not hurt them.
    Categorical columns:
      * OneHotEncoder: one 0/1 column per category value.
        handle_unknown="ignore": a value never seen in training becomes
        all zeros instead of crashing.

    All "fit" steps (medians, means, categories) are learned from the
    training fold only, because they live inside the Pipeline. This is
    another way we avoid leakage during cross-validation.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([
        ("num", numeric, numeric_cols),
        ("cat", categorical, categorical_cols),
    ])


# ---------------------------------------------------------------------------
# 2. Models and their grids
# ---------------------------------------------------------------------------
# Each entry: name -> (estimator, parameter grid, accepts sample_weight?)
# Grid keys start with "model__" because the estimator sits inside a
# Pipeline step called "model".
# kNN cannot use sample weights in sklearn, so it is trained unweighted.
def regression_models() -> dict:
    rs = C.RANDOM_STATE
    models = {
        "Ridge": (
            Ridge(),
            {"model__alpha": [0.01, 0.1, 1, 10, 100, 1000]},   # bigger = more regularized
            True),
        "kNN": (
            KNeighborsRegressor(),
            {"model__n_neighbors": [15, 30, 60, 120],             # how many neighbours vote
             "model__weights": ["uniform", "distance"]},        # equal vs. closer counts more
            False),
        "Random forest": (
            RandomForestRegressor(random_state=rs, n_jobs=1),
            {"model__n_estimators": [200],                      # more trees = slower, rarely much better
             "model__max_depth": [6, 12, None],                 # None = grow until leaves are pure
             "model__min_samples_leaf": [5, 20],                # bigger leaves = smoother model
             "model__max_features": [0.33, 1.0]},               # share of features per split
            True),
    }
    if HAS_LIGHTGBM:
        models["Gradient boosting"] = (
            LGBMRegressor(random_state=rs, verbose=-1, n_jobs=1),
            {"model__n_estimators": [200, 500, 1000],
             "model__learning_rate": [0.03, 0.1],
             "model__num_leaves": [15, 31]},
            True)
    else:
        models["Gradient boosting"] = (
            HistGradientBoostingRegressor(random_state=rs),
            {"model__max_iter": [200, 500],
             "model__learning_rate": [0.03, 0.1],
             "model__max_leaf_nodes": [15, 31]},
            True)
    return models


def classification_models() -> dict:
    """
    Define classifiers for predicting whether obesity rises by at least 2 pp.
    Rising cases are the minority class (about 29% of rows), so models that
    support it use class_weight="balanced": mistakes on that class cost more.
    """
    rs = C.RANDOM_STATE
    models = {
        "Logistic regression": (
            LogisticRegression(max_iter=5000, class_weight="balanced"),
            {"model__C": [0.001, 0.01, 0.1, 1, 10, 100]},                   # smaller C = more regularized
            True),
        "kNN": (
            KNeighborsClassifier(),
            {"model__n_neighbors": [5, 15, 30, 60],
             "model__weights": ["uniform", "distance"]},
            False),
        "Random forest": (
            RandomForestClassifier(random_state=rs, n_jobs=1,
                                   class_weight="balanced_subsample"),
            {"model__n_estimators": [200],
             "model__max_depth": [6, 12, None],
             "model__min_samples_leaf": [5, 20]},
            True),
    }
    if HAS_LIGHTGBM:
        models["Gradient boosting"] = (
            LGBMClassifier(random_state=rs, verbose=-1, n_jobs=1, class_weight="balanced"),
            {"model__n_estimators": [200, 500],
             "model__learning_rate": [0.03, 0.1],
             "model__num_leaves": [15, 31]},
            True)
    else:
        models["Gradient boosting"] = (
            HistGradientBoostingClassifier(random_state=rs, class_weight="balanced"),
            {"model__max_iter": [200, 500],
             "model__learning_rate": [0.03, 0.1],
             "model__max_leaf_nodes": [15, 31]},
            True)
    return models


# ---------------------------------------------------------------------------
# 3. Tuning with GridSearchCV + GroupKFold
# ---------------------------------------------------------------------------
def cv_groups(df: pd.DataFrame) -> pd.Series:
    """Which rows must stay together in one CV fold (see CV_GROUP_BY in config)."""
    return df["state"] if C.CV_GROUP_BY == "state" else df["subgroup_id"]


def tune_and_fit(estimator, grid: dict, uses_weight: bool,
                 X: pd.DataFrame, y: np.ndarray, groups: pd.Series,
                 weight: np.ndarray, numeric_cols: list, categorical_cols: list,
                 scoring: str, fixed_params: dict = None):
    """
    Build preprocessing + model, tune it, and refit on all training rows.

    scoring:
        "neg_mean_absolute_error" for regression (sklearn maximizes scores,
        so MAE is negated: -0.8 is better than -1.2)
        "average_precision" for classification (= PR-AUC)

    fixed_params:
        If given, skip the grid search and use these settings directly.
        Used by the sensitivity analysis, which re-uses the settings found
        in the main run.

    Returns (fitted_pipeline, best_params, best_cv_score)
    """
    pipe = Pipeline([
        ("prep", make_preprocessor(numeric_cols, categorical_cols)),
        ("model", estimator),
    ])
    # Sample weights go to the model's .fit() through the pipeline. The name
    # "model__sample_weight" means "the sample_weight argument of the step
    # called model".
    fit_kwargs = {"model__sample_weight": weight} if uses_weight else {}

    if fixed_params is not None:
        pipe.set_params(**fixed_params)
        pipe.fit(X, y, **fit_kwargs)
        return pipe, fixed_params, np.nan

    search = GridSearchCV(
        pipe, grid,
        cv=GroupKFold(n_splits=C.N_CV_FOLDS),
        scoring=scoring,
        n_jobs=-1,          # use all CPU cores
        refit=True,         # after the search, refit the best settings on ALL training rows
    )
    # Note: the CV *score* is unweighted (plain MAE / PR-AUC per fold), while
    # the *training* inside each fold uses the sample weights.
    search.fit(X, y, groups=groups, **fit_kwargs)
    return search.best_estimator_, search.best_params_, search.best_score_
