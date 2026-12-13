"""
config.py
=========
One place for every setting the project uses.

Why a config file?
    If we hard-code numbers (years, thresholds, file paths) inside many
    scripts, it is easy to change one copy and forget the others. Keeping
    them here means every script reads the same values, and the report can
    point to a single file that documents our choices.

Nothing in this file runs any analysis. Other files do:
    from config import *
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# 1. File paths
# ---------------------------------------------------------------------------
# PROJECT_DIR is the folder this file lives in. All other paths are built
# from it, so the code works no matter where you clone the repository.
PROJECT_DIR = Path(__file__).resolve().parent

# Put the CSV you downloaded from Data.gov / data.cdc.gov here.
# Download link (CSV):
#   https://data.cdc.gov/api/views/hn4x-zwk7/rows.csv?accessType=DOWNLOAD
RAW_CSV = PROJECT_DIR / "data" / "raw" / "Nutrition_Physical_Activity_and_Obesity_BRFSS.csv"

# Intermediate files we create (so later steps do not redo earlier ones).
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
CLEAN_LONG_CSV = PROCESSED_DIR / "clean_long.csv"      # cleaned, still "long" format
WIDE_CSV = PROCESSED_DIR / "wide_panel.csv"            # one row per subgroup-year
MODEL_TABLE_CSV = PROCESSED_DIR / "model_table.csv"    # features + targets

# Outputs that go into the report / poster.
RESULTS_DIR = PROJECT_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

# ---------------------------------------------------------------------------
# 2. Which survey questions we use
# ---------------------------------------------------------------------------
# Every row of the raw table answers one "question" (an indicator), identified
# by a QuestionID. The obesity question is our target.
#   Q036 = "Percent of adults aged 18 years and older who have obesity"
# data_prep.py checks that Q036 really is the obesity question in your file
# and stops with a clear message if CDC ever renumbers it.
TARGET_QID = "Q036"

# Short, readable column names for each question. Any question in the file
# that is NOT listed here still gets used, under the name "q_<QuestionID>".
# (Run explore_data.py once to print the full list of questions in your file
# and double-check these labels against the question text.)
QUESTION_NAMES = {
    "Q036": "obesity",
    "Q037": "overweight",
    "Q018": "fruit_lt1",        # eats fruit less than once a day
    "Q019": "veg_lt1",          # eats vegetables less than once a day
    "Q043": "aerobic_150",      # 150+ min/week moderate aerobic activity
    "Q044": "aerobic150_muscle",# 150+ min aerobic AND muscle strengthening
    "Q045": "aerobic_300",      # 300+ min/week aerobic activity
    "Q046": "muscle_2days",     # muscle strengthening 2+ days/week
    "Q047": "no_leisure_pa",    # no leisure-time physical activity
}

# ---------------------------------------------------------------------------
# 3. Which places we keep
# ---------------------------------------------------------------------------
# "US" is the national total. It is an average of the states, not a separate
# place, so keeping it would double-count people. We drop it.
DROP_LOCATIONS = {"US"}

# U.S. Census regions. Used as a categorical feature ("region").
# Territories (PR, GU, VI) are not in a census region, so they get their own.
CENSUS_REGION = {
    # Northeast
    "CT": "Northeast", "ME": "Northeast", "MA": "Northeast", "NH": "Northeast",
    "RI": "Northeast", "VT": "Northeast", "NJ": "Northeast", "NY": "Northeast",
    "PA": "Northeast",
    # Midwest
    "IL": "Midwest", "IN": "Midwest", "MI": "Midwest", "OH": "Midwest",
    "WI": "Midwest", "IA": "Midwest", "KS": "Midwest", "MN": "Midwest",
    "MO": "Midwest", "NE": "Midwest", "ND": "Midwest", "SD": "Midwest",
    # South
    "DE": "South", "DC": "South", "FL": "South", "GA": "South", "MD": "South",
    "NC": "South", "SC": "South", "VA": "South", "WV": "South", "AL": "South",
    "KY": "South", "MS": "South", "TN": "South", "AR": "South", "LA": "South",
    "OK": "South", "TX": "South",
    # West
    "AZ": "West", "CO": "West", "ID": "West", "MT": "West", "NV": "West",
    "NM": "West", "UT": "West", "WY": "West", "AK": "West", "CA": "West",
    "HI": "West", "OR": "West", "WA": "West",
}
TERRITORY_REGION = "Territory"

# ---------------------------------------------------------------------------
# 4. How we define a "subgroup"  (professor's feedback #1)
# ---------------------------------------------------------------------------
# CDC already splits each state into groups along ONE dimension at a time
# (sex, age, education, income, race/ethnicity) plus a "Total" row.
# The table never crosses two dimensions (there is no "low-income women"
# row). So the most granular unit the data supports is:
#
#       state  x  stratification category  x  stratification value
#   e.g. "OH | Income | Less than $15,000"
#
# We keep every such unit as its own subgroup and model ALL categories
# together in one model. The category ("Income") and the value
# ("Less than $15,000") are features. This way:
#   * every subgroup is defined the same way (always one CDC stratum);
#   * we never mix definitions inside one unit;
#   * feature importance later tells us which kinds of groups matter.
#
# Strata values we drop because they are not a real group:
DROP_STRATA_VALUES = {"Data not reported"}

# Some files call the sex category "Gender" and others "Sex".
# We rename to one label so the code does not care.
CATEGORY_RENAME = {"Gender": "Sex"}

# ---------------------------------------------------------------------------
# 5. Forecast design
# ---------------------------------------------------------------------------
HORIZON = 2                 # predict year t+2 from information up to year t
LAGS = [0, 2, 4]            # use obesity at t, t-2 and t-4  (0 means "t")

# Classification target: did obesity rise by at least this many
# PERCENTAGE POINTS between t and t+2? (e.g. 30.0% -> 32.0% is +2 points)
RISE_THRESHOLD_PP = 2.0

# Diet and activity questions are not asked every year (see explore_data.py):
# physical-activity items: odd years 2011-2019, then 2023;
# fruit/vegetable items: 2017, 2019, 2021, 2025 only.
# For a year with no survey we carry the latest earlier value forward,
# up to 3 years. Values are never copied backward from the future.
FFILL_LIMIT_YEARS = 3

# Time split. The test set is the last N target years in your file.
# Training uses target years up to (first test year - HORIZON), so that
# every training label was already observed when a test forecast is made.
# Example: if the data ends in 2024 -> test targets 2023, 2024;
#          training targets <= 2021 (matches the proposal).
N_TEST_TARGET_YEARS = 2

# A test row counts as "reliable" if its 95% CI is at most this wide
# (in percentage points). Used to report results on reliable rows separately.
RELIABLE_CI_WIDTH = 10.0

# ---------------------------------------------------------------------------
# 6. Model tuning
# ---------------------------------------------------------------------------
RANDOM_STATE = 42           # makes results repeatable
N_CV_FOLDS = 5              # 5-fold cross-validation (GroupKFold)

# What defines a "group" in GroupKFold.
#   "state"    -> all subgroups of one state are in the same fold (strictest).
#   "subgroup" -> each state-subgroup is kept in one fold (what the proposal says).
# We default to "state" because the subgroups of one state share the same
# survey respondents (a person is in a Sex row AND an Income row), so
# splitting a state across folds would let information slip between them.
CV_GROUP_BY = "state"

# Regression target mode.
#   "change" -> models learn (obesity_t+2 - obesity_t); we add obesity_t back
#               to get the predicted level. This addresses challenge (1) in
#               the proposal: rates change slowly, so learning the change is
#               easier than re-learning the level.
#   "level"  -> models learn obesity_t+2 directly.
# Either way, all regression metrics are computed on the LEVEL (%).
TARGET_MODE = "change"

# k-means: which k values to try (elbow method + silhouette score).
KMEANS_K_RANGE = range(2, 9)
# Set to an integer to force a k; None = pick the k with the best silhouette.
KMEANS_K_FIXED = None

# Success rule from the proposal: best model beats BOTH baselines by >= 10%
# in test MAE, overall and within income and race/ethnicity groups.
SUCCESS_IMPROVEMENT = 0.10
SUCCESS_CATEGORIES = ["Income", "Race/Ethnicity"]

# Sensitivity analysis from the proposal: rerun without the 2020 survey year.
COVID_YEAR = 2020
