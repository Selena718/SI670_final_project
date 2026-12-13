"""
clustering.py  (owner: Xinyi Luo)
=================================
Unsupervised part of the project: group subgroups by the SHAPE of their
recent obesity trend with k-means, then use the group label as a feature.

The idea
--------
Two subgroups can have very different obesity LEVELS (25% vs 40%) but the
same SHAPE (both flat, or both rising fast). Shape may say more about the
next two years than level does. So for each row we take its obesity values
from t-4 to t and subtract the row's own average:

    raw window:   [30, 31, 31, 32, 33]   mean = 31.4
    shape:        [-1.4, -0.4, -0.4, 0.6, 1.6]   -> "steady rise"

k-means then groups rows with similar shapes. Typical clusters are things
like "flat", "steady rise", "falling", "jumped recently".

How we avoid leakage  (professor's feedback #2)
-----------------------------------------------
1. The inputs are ONLY obesity at t-4 ... t. The target (year t+2) is never
   part of the clustering input, so the cluster label carries no
   information about the answer.
2. k-means is FIT on training rows only. Test rows are only ASSIGNED to the
   nearest existing cluster center (.predict), they never move the centers.
3. The number of clusters k is also chosen on training rows only.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from src.features import TRAJ_COLS  # noqa: E402

# Label for rows whose window has too few real values to have a shape.
NO_HISTORY = "insufficient_history"
MIN_POINTS = 3   # need at least 3 of the 5 years to describe a shape


def trajectory_shapes(df: pd.DataFrame):
    """
    Build the k-means input for every row.

    Steps:
      1. Take the 5 yearly obesity values t-4..t (TRAJ_COLS).
      2. Fill a missing year by straight-line interpolation between its
         neighbours IN THE SAME WINDOW (all of these years are <= t, so this
         uses no future information).
      3. Subtract the row mean -> only the shape is left, not the level.

    Returns
        shapes : 2-D numpy array, one row per usable row of df
        usable : boolean mask (True = enough history to have a shape)
    """
    window = df[TRAJ_COLS].astype(float)
    usable = (window.notna().sum(axis=1) >= MIN_POINTS).to_numpy()

    filled = window.interpolate(axis=1, limit_direction="both")
    shapes = filled.sub(filled.mean(axis=1), axis=0).to_numpy()
    return shapes[usable], usable


def choose_k(train_shapes: np.ndarray):
    """
    Try every k in KMEANS_K_RANGE on TRAINING shapes and record:
      * inertia (within-cluster sum of squares) -> for the elbow plot.
        It always goes down as k grows; we look for the "elbow" where it
        stops dropping much.
      * silhouette score (between -1 and 1). Higher = clusters are compact
        and well separated. We pick the k with the highest silhouette,
        unless KMEANS_K_FIXED is set in config.py.

    Silhouette is slow on many rows, so it is computed on a random sample of
    up to 5,000 rows (sklearn's sample_size option).
    """
    rows = []
    for k in C.KMEANS_K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit(train_shapes)
        sil = silhouette_score(train_shapes, km.labels_,
                               sample_size=min(5000, len(train_shapes)),
                               random_state=C.RANDOM_STATE)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    scores = pd.DataFrame(rows)

    best_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
    chosen = C.KMEANS_K_FIXED or best_k
    print(f"[clustering] silhouette is highest at k={best_k}; using k={chosen}")
    return chosen, scores


def plot_k_selection(scores: pd.DataFrame, chosen_k: int, path: Path) -> None:
    """Elbow plot (left) and silhouette plot (right) side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(scores["k"], scores["inertia"], marker="o")
    axes[0].set(title="Elbow method", xlabel="k (number of clusters)",
                ylabel="Inertia (within-cluster SS)")
    axes[1].plot(scores["k"], scores["silhouette"], marker="o", color="#DD8452")
    axes[1].set(title="Silhouette score", xlabel="k (number of clusters)",
                ylabel="Silhouette (higher is better)")
    for ax in axes:
        ax.axvline(chosen_k, color="gray", linestyle="--")
    fig.suptitle("Choosing k on training rows only")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


class TrendClusterer:
    """
    Small wrapper so the pipeline can do:
        tc = TrendClusterer().fit(train)      # learns k and cluster centers
        train["traj_cluster"] = tc.assign(train)
        test["traj_cluster"]  = tc.assign(test)   # nearest center, no refit
    """

    def __init__(self):
        self.k = None
        self.kmeans = None
        self.k_scores = None
        self.order = None   # maps raw k-means label -> readable label

    def fit(self, train: pd.DataFrame):
        shapes, _ = trajectory_shapes(train)
        self.k, self.k_scores = choose_k(shapes)
        self.kmeans = KMeans(n_clusters=self.k, n_init=10,
                             random_state=C.RANDOM_STATE).fit(shapes)

        # k-means numbers clusters in random order. Re-number them by how
        # much the center rises from t-4 to t, so "trend_0" is always the
        # most falling shape and "trend_{k-1}" the most rising. This makes
        # the labels easy to talk about in the report and poster.
        rise = self.kmeans.cluster_centers_[:, -1] - self.kmeans.cluster_centers_[:, 0]
        self.order = {raw: new for new, raw in enumerate(np.argsort(rise))}
        return self

    def assign(self, df: pd.DataFrame) -> pd.Series:
        """Cluster label for every row of df (text, used as a categorical feature)."""
        shapes, usable = trajectory_shapes(df)
        labels = np.full(len(df), NO_HISTORY, dtype=object)
        if usable.any():
            raw = self.kmeans.predict(shapes)          # nearest center, no refitting
            labels[usable] = [f"trend_{self.order[r]}" for r in raw]
        return pd.Series(labels, index=df.index, name="traj_cluster")

    def centers_table(self) -> pd.DataFrame:
        """Cluster centers (the 'average shape' of each cluster), in readable order."""
        centers = pd.DataFrame(self.kmeans.cluster_centers_, columns=TRAJ_COLS)
        centers.index = [f"trend_{self.order[i]}" for i in range(self.k)]
        return centers.sort_index()

    def plot_centers(self, train: pd.DataFrame, path: Path) -> None:
        """
        One line per cluster: the average trend shape, with the share of
        training rows in that cluster in the legend. Good poster figure.
        """
        centers = self.centers_table()
        share = self.assign(train).value_counts(normalize=True)
        x = [-4, -3, -2, -1, 0]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, row in centers.iterrows():
            ax.plot(x, row.values, marker="o",
                    label=f"{name} ({share.get(name, 0):.0%} of rows)")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_xticks(x, ["t-4", "t-3", "t-2", "t-1", "t"])
        ax.set_ylabel("Obesity minus its own 5-year mean (pp)")
        ax.set_title("Trend shapes found by k-means (training rows)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)
