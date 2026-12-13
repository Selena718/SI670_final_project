"""
data_prep.py  (owner: Ruoyu Shao)
=================================
Step 1 of the pipeline: turn CDC's raw CSV into a clean panel.

What the raw file looks like
----------------------------
The raw table is "long": ONE number per row. A row says, for example:
    "In 2019, in Ohio, among adults with income < $15,000,
     41.2% have obesity (95% CI 37.0-45.6, sample size 812)."
The same state-year-subgroup appears on many rows, one per question.

What we turn it into
--------------------
A "wide" panel: ONE row per (subgroup, year), ONE column per question.

    subgroup_id               year  obesity  overweight  no_leisure_pa ...
    OH|Income|Less than $15k  2019  41.2     30.5        38.0

Main functions (called in order by run_pipeline.py):
    load_raw()     read the CSV and give the columns simple names
    clean_long()   keep the rows/columns we need, fix types, define subgroups
    make_wide()    pivot to one row per subgroup-year and fill odd-year gaps
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Let this file import config.py from the project folder (one level up).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
def _normalize_column_name(name: str) -> str:
    """
    Make column names predictable.

    CDC has published this table with slightly different headers over time
    (e.g. "High_Confidence_Limit " with a trailing space, or all lower case
    when downloaded through the API). Lower-casing and stripping spaces means
    the rest of our code can always use the same names, e.g.
        "High_Confidence_Limit " -> "high_confidence_limit"
        "YearStart"              -> "yearstart"
    """
    return name.strip().lower().replace(" ", "_")


def load_raw(path=C.RAW_CSV) -> pd.DataFrame:
    """Read the raw CSV exactly as downloaded, with normalized column names."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"\nCould not find the raw data file:\n    {path}\n"
            "Download the CSV from Data.gov (see README.md) and save it at that "
            "path, or change RAW_CSV in config.py."
        )
    # low_memory=False: read the whole file before guessing column types,
    # which avoids pandas "mixed types" warnings on this file.
    df = pd.read_csv(path, low_memory=False)
    df.columns = [_normalize_column_name(c) for c in df.columns]
    print(f"[load_raw] {len(df):,} rows, {df.shape[1]} columns read from {path.name}")
    return df


# ---------------------------------------------------------------------------
# 2. Clean (still long format)
# ---------------------------------------------------------------------------
# The only raw columns we need, and the short names we give them.
RAW_TO_CLEAN = {
    "yearstart": "year",
    "locationabbr": "state",
    "questionid": "qid",
    "question": "question",
    "data_value": "value",                    # the prevalence, in %
    "low_confidence_limit": "ci_low",         # lower end of the 95% CI
    "high_confidence_limit": "ci_high",       # upper end of the 95% CI
    "sample_size": "n",                       # number of survey respondents
    "stratificationcategory1": "strat_cat",   # e.g. "Income"
    "stratification1": "strat_val",           # e.g. "Less than $15,000"
}


def _to_number(series: pd.Series) -> pd.Series:
    """
    Convert a column to numbers. Some exports write sample sizes as "1,367"
    (with a comma). Anything that is not a number becomes NaN (missing).
    """
    return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False),
                         errors="coerce")


def clean_long(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only what we need and make it tidy.

    Returns a long table with columns:
        state, year, qid, question, var, value, ci_low, ci_high, ci_width, n,
        strat_cat, strat_val, subgroup_id
    """
    missing = [c for c in RAW_TO_CLEAN if c not in raw.columns]
    if missing:
        raise KeyError(f"These expected columns are missing from the raw file: {missing}\n"
                       f"Columns found: {list(raw.columns)}")

    df = raw.copy()

    # Keep only "Value" rows if the file has a value-type column.
    # (In this table every row is a percentage "Value", but checking is cheap.)
    if "data_value_type" in df.columns:
        df = df[df["data_value_type"].astype(str).str.strip().str.lower() == "value"]

    # Some years could be multi-year averages (yearstart != yearend). We only
    # want single-year estimates, so drop those rows if they exist.
    if "yearend" in df.columns:
        multi_year = df["yearstart"] != df["yearend"]
        if multi_year.any():
            print(f"[clean_long] dropping {multi_year.sum():,} multi-year rows")
        df = df[~multi_year]

    df = df[list(RAW_TO_CLEAN)].rename(columns=RAW_TO_CLEAN)

    # --- types -------------------------------------------------------------
    df["year"] = _to_number(df["year"]).astype("Int64")
    for col in ["value", "ci_low", "ci_high", "n"]:
        df[col] = _to_number(df[col])
    for col in ["state", "qid", "question", "strat_cat", "strat_val"]:
        df[col] = df[col].astype(str).str.strip()

    # --- places ------------------------------------------------------------
    # Drop the national "US" rows (an average of states, not a place).
    df = df[~df["state"].isin(C.DROP_LOCATIONS)]

    # --- subgroups (professor's feedback #1) -------------------------------
    # Use one name for the sex category, then drop non-groups such as
    # "Data not reported" in the income category.
    df["strat_cat"] = df["strat_cat"].replace(C.CATEGORY_RENAME)
    df = df[~df["strat_val"].isin(C.DROP_STRATA_VALUES)]

    # One ID per subgroup. Each ID is exactly ONE CDC stratum in ONE state,
    # so every subgroup is defined the same way. Example:
    #     "OH|Income|Less than $15,000"
    df["subgroup_id"] = df["state"] + "|" + df["strat_cat"] + "|" + df["strat_val"]

    # --- check that our target question is really obesity -------------------
    target_text = df.loc[df["qid"] == C.TARGET_QID, "question"].unique()
    if len(target_text) == 0 or "obes" not in target_text[0].lower():
        raise ValueError(
            f"QuestionID {C.TARGET_QID} is not the obesity question in this file "
            f"(found: {target_text}). Run explore_data.py to list the questions "
            f"and update TARGET_QID in config.py."
        )

    # --- readable variable names ------------------------------------------
    df["var"] = df["qid"].map(C.QUESTION_NAMES)
    df["var"] = df["var"].fillna("q_" + df["qid"])  # unknown questions -> "q_Q0xx"

    # --- CI width = how uncertain each estimate is (in percentage points) ---
    df["ci_width"] = df["ci_high"] - df["ci_low"]

    # --- duplicates --------------------------------------------------------
    key = ["subgroup_id", "year", "qid"]
    n_dup = df.duplicated(key).sum()
    if n_dup:
        print(f"[clean_long] WARNING: {n_dup} duplicate rows found; keeping the first of each")
        df = df.drop_duplicates(key, keep="first")

    # Rows with no value are suppressed cells (sample too small) or
    # questions not asked that year. We keep them out of the long table; the
    # wide table will simply show NaN for them, and the models get a
    # "was missing" indicator (see models.py).
    n_missing = df["value"].isna().sum()
    print(f"[clean_long] {n_missing:,} rows have no value (suppressed or not asked); dropped")
    df = df.dropna(subset=["value", "year"])
    df["year"] = df["year"].astype(int)

    print(f"[clean_long] kept {len(df):,} rows | "
          f"{df['state'].nunique()} locations | "
          f"{df['subgroup_id'].nunique():,} subgroups | "
          f"years {df['year'].min()}-{df['year'].max()}")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Pivot to wide and fill odd-year gaps
# ---------------------------------------------------------------------------
def make_wide(long_df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per (subgroup, year), one column per question.

    Also adds, for the obesity question only:
        obesity_ci_width  how wide its 95% CI is (reliability signal)
        obesity_n         its sample size (used as a weight)

    Then makes sure every subgroup has a row for EVERY year in the data
    (filled with NaN when missing). This matters because later we build lags
    with .shift(): shift(2) must mean "two years earlier", not "two rows
    earlier". With a complete year grid, rows and years line up.
    """
    id_cols = ["subgroup_id", "state", "strat_cat", "strat_val"]

    # 3a. Prevalence values: pivot "var" into columns.
    values = long_df.pivot_table(index=id_cols + ["year"], columns="var",
                                 values="value", aggfunc="first")
    values.columns.name = None

    # 3b. Reliability info for the obesity question.
    target_var = C.QUESTION_NAMES.get(C.TARGET_QID, "q_" + C.TARGET_QID)
    ob = (long_df[long_df["var"] == target_var]
          .set_index(id_cols + ["year"])[["ci_width", "n"]]
          .rename(columns={"ci_width": "obesity_ci_width", "n": "obesity_n"}))

    wide = values.join(ob, how="left").reset_index()

    # 3c. Complete year grid for every subgroup.
    all_years = np.arange(wide["year"].min(), wide["year"].max() + 1)
    subgroups = wide[id_cols].drop_duplicates()
    grid = subgroups.merge(pd.DataFrame({"year": all_years}), how="cross")
    wide = grid.merge(wide, on=id_cols + ["year"], how="left")
    wide = wide.sort_values(["subgroup_id", "year"]).reset_index(drop=True)

    # 3d. Fill survey gaps for diet/activity questions.
    # These questions are not asked every year (activity: odd years
    # 2011-2019 and 2023; fruit/vegetables: 2017, 2019, 2021, 2025).
    # For a year without a survey we copy the latest earlier value, up to
    # FFILL_LIMIT_YEARS years back. We use forward fill ONLY:
    # a value from the future is never copied backward, so no future
    # information enters the features.
    # The obesity and overweight questions are asked every year, so they are
    # NOT filled: a missing obesity value stays missing.
    behaviour_vars = [c for c in values.columns
                      if c not in (target_var, C.QUESTION_NAMES.get("Q037", "overweight"))]
    wide[behaviour_vars] = (wide.groupby("subgroup_id")[behaviour_vars]
                                .ffill(limit=C.FFILL_LIMIT_YEARS))

    # 3e. Census region (categorical feature).
    wide["region"] = wide["state"].map(C.CENSUS_REGION).fillna(C.TERRITORY_REGION)

    print(f"[make_wide] {len(wide):,} subgroup-year rows; question columns: "
          f"{sorted(values.columns)}")
    return wide


# Allows running this step alone:  python src/data_prep.py
if __name__ == "__main__":
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean = clean_long(load_raw())
    clean.to_csv(C.CLEAN_LONG_CSV, index=False)
    wide = make_wide(clean)
    wide.to_csv(C.WIDE_CSV, index=False)
    print(f"Saved {C.CLEAN_LONG_CSV.name} and {C.WIDE_CSV.name} in {C.PROCESSED_DIR}")
