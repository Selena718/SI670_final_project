"""
baselines.py  (owner: Yiting Wen)
=================================
Two simple forecasts that any ML model must beat (from the proposal).

1. Persistence ("last value"):
       forecast for t+2 = obesity in year t
   Obesity changes slowly, so this is surprisingly hard to beat.

2. Linear trend ("straight-line trend"):
       draw a straight line through the last three yearly values
       (t-2, t-1, t) and extend it 2 years forward.
   If fewer than 2 of those 3 years are observed, a line cannot be drawn,
   so we fall back to persistence for that row.

For the classification task ("will obesity rise by >= 2 pp?"):
   * persistence always predicts "no rise" (its forecast change is 0),
   * the trend baseline predicts "rise" when its forecast change >= 2 pp.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C


def persistence_forecast(df: pd.DataFrame) -> np.ndarray:
    """Predicted obesity at t+2 = obesity at t."""
    return df["obesity_lag0"].to_numpy(dtype=float)


def linear_trend_forecast(df: pd.DataFrame) -> np.ndarray:
    """
    Fit a line y = a + b*x through the last three yearly points and
    evaluate it at x = +HORIZON.

    x is "years relative to t":  t-2 -> -2,  t-1 -> -1,  t -> 0
    The forecast is then  y(t+2) = a + b*2.

    np.polyfit(x, y, 1) returns [b, a] (slope first, then intercept).
    """
    window = df[["traj_tminus2", "traj_tminus1", "traj_t"]].to_numpy(dtype=float)
    x_all = np.array([-2.0, -1.0, 0.0])
    preds = persistence_forecast(df).copy()      # start from the fallback

    for i, y in enumerate(window):
        ok = ~np.isnan(y)
        if ok.sum() >= 2:                         # need 2+ points for a line
            b, a = np.polyfit(x_all[ok], y[ok], 1)
            preds[i] = a + b * C.HORIZON
    return preds


def baseline_predictions(df: pd.DataFrame) -> dict:
    """
    All baseline outputs in one dictionary:
        {"Persistence": {"level": ..., "rise_score": ..., "rise_label": ...},
         "Linear trend": {...}}

    rise_score  a number where "bigger = more likely to rise" (the forecast
                change). Needed for PR-AUC, which ranks rows by score.
    rise_label  0/1 prediction (score >= threshold). Needed for F1.
    """
    out = {}
    for name, level in [("Persistence", persistence_forecast(df)),
                        ("Linear trend", linear_trend_forecast(df))]:
        change = level - df["obesity_lag0"].to_numpy(dtype=float)
        out[name] = {
            "level": level,
            "rise_score": change,
            "rise_label": (change >= C.RISE_THRESHOLD_PP).astype(int),
        }
    return out
