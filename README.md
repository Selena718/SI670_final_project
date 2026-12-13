# Forecasting Obesity Trends in State Subgroups

SI 670 Applied Machine Learning, Fall 2026. Team BAQI: Yiting Wen, Ruoyu Shao, Xinyi Luo.

We forecast, two years ahead, the adult obesity rate of each state subgroup
(e.g. Ohio adults earning under $15,000), and whether it will rise by 2 or
more percentage points. We compare three model families (linear,
instance-based, tree-based) against two simple baselines, using a strict
time-based split.

## 1. Setup

```bash
pip install -r requirements.txt
```

Python 3.10 or newer. LightGBM is optional; without it the code uses
scikit-learn's `HistGradientBoosting` and prints a note.

## 2. Data

Source: CDC, *Nutrition, Physical Activity, and Obesity – Behavioral Risk
Factor Surveillance System*, via
[Data.gov](https://catalog.data.gov/dataset/nutrition-physical-activity-and-obesity-behavioral-risk-factor-surveillance-system).

1. Download the CSV:
   <https://data.cdc.gov/api/views/hn4x-zwk7/rows.csv?accessType=DOWNLOAD>
2. Save it as `data/raw/Nutrition_Physical_Activity_and_Obesity_BRFSS.csv`
   (or change `RAW_CSV` in `config.py`).

The data file is not committed to the repository (see `.gitignore`).

## 3. Run

```bash
python src/explore_data.py     # first look at the data (questions, years, missing cells)
python run_pipeline.py --quick # small grids: checks everything runs (~2 min)
python run_pipeline.py         # full run used for the report (~15-30 min; the random forest grid is the slow part)
```

Results are written to `results/tables/` (CSV) and `results/figures/` (PNG),
plus a short `results/summary.txt`.

## 4. What is in the code

| File | Owner | What it does |
| --- | --- | --- |
| `config.py` | all | Every setting: paths, years, thresholds, CV choices |
| `src/data_prep.py` | Ruoyu | Load raw CSV, clean, define subgroups, pivot to subgroup-year panel, fill odd-year gaps forward only |
| `src/features.py` | Ruoyu | Lag features (t, t-2, t-4), slope, targets at t+2, time split |
| `src/leakage_checks.py` | Ruoyu | Automatic tests that no feature uses future information |
| `src/clustering.py` | Xinyi | k-means on trend shape (t-4..t only), k chosen by elbow + silhouette on training rows |
| `src/baselines.py` | Yiting | Persistence and linear-trend baselines |
| `src/models.py` | Yiting, Xinyi | Shared preprocessing, Ridge/logistic, kNN, random forest, gradient boosting; GridSearchCV + GroupKFold |
| `src/evaluate.py` | Yiting | MAE/RMSE, PR-AUC/F1, results by subgroup, success rule, figures |
| `src/interpret.py` | Xinyi | Ridge coefficients and tree feature importances |
| `src/explore_data.py` | all | Exploratory tables and figures |
| `run_pipeline.py` | all | Runs every step in order |

## 5. Key design choices

* **Subgroups.** Each unit is one CDC stratum in one state
  (state × category × value, e.g. `OH|Income|Less than $15,000`). CDC never
  crosses two dimensions, so this is the most granular unit available. All
  categories are modeled together; category and value are features, and we
  report errors per category.
* **No leakage.** Features use years ≤ t; targets are year t+2. Test targets
  are the last two years; training targets end two years before the first
  test year. Imputation, scaling, encoding and k-means are all fit on
  training data only. The k-means input never includes the target.
  `src/leakage_checks.py` tests these rules every run.
* **Tuning.** GridSearchCV with 5-fold GroupKFold on the training set. All
  rows of one state stay in the same fold (`CV_GROUP_BY` in `config.py`).
* **Model selection.** The "best model" is chosen by cross-validation error,
  never by test error.
* **Interpretation.** Feature importance shows what a model uses, not what
  causes obesity to change.

## 6. Code origin

*TODO before submission:* the course requires at least 75% original code
and asks us to mark any code that is not our own. List here which files or
functions were written by the team, which were adapted from other sources
(with links), and any AI assistance, following the course policy.
Libraries (pandas, scikit-learn, LightGBM, matplotlib) are used only
through their public APIs.
