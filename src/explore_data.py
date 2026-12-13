"""
explore_data.py  (whole team; run this FIRST, once)
====================================================
A quick look at the data before modeling. It answers questions we need
for the Dataset section of the report:

    * Which questions (QuestionIDs) are in the file, and what do they mean?
    * Which years is each question asked in? (diet/activity items have gaps)
    * Which subgroup categories and values exist?
    * How many cells are suppressed / missing?
    * What does the obesity trend look like over time?

Run:   python src/explore_data.py
Output: printed tables + figures in results/figures/eda_*.png
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed (works on any computer)
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from src.data_prep import load_raw, clean_long  # noqa: E402


def main():
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_raw()

    # ------------------------------------------------------------------
    # 1. Every question in the file. Use this to check QUESTION_NAMES in
    #    config.py: the labels there should match the question text here.
    # ------------------------------------------------------------------
    questions = (raw.groupby(["questionid", "question"]).size()
                    .reset_index(name="n_rows").sort_values("questionid"))
    print("\n=== Questions in the file ===")
    for _, r in questions.iterrows():
        label = C.QUESTION_NAMES.get(r["questionid"], "(no short name -> q_" + r["questionid"] + ")")
        print(f"{r['questionid']:>5}  {label:<20} {r['n_rows']:>7,} rows  {r['question']}")
    questions.to_csv(C.TABLE_DIR / "eda_questions.csv", index=False)

    # ------------------------------------------------------------------
    # 2. Clean, then look at the cleaned table.
    # ------------------------------------------------------------------
    df = clean_long(raw)

    # Which years each question has data. Diet and activity items are
    # missing in many years; this decides FFILL_LIMIT_YEARS in config.py.
    years_by_q = (df.groupby(["var", "year"]).size().unstack(fill_value=0))
    print("\n=== Number of rows per question (rows) and year (columns) ===")
    print(years_by_q.to_string())
    years_by_q.to_csv(C.TABLE_DIR / "eda_rows_by_question_year.csv")

    # Subgroup categories and values. This is the list of "strata" that our
    # subgroups are built from (one category at a time).
    print("\n=== Subgroup categories and values ===")
    strata = df.groupby(["strat_cat", "strat_val"]).size().rename("n_rows")
    print(strata.to_string())
    strata.to_csv(C.TABLE_DIR / "eda_strata.csv")

    # Missing (suppressed) obesity cells by category, from the RAW file.
    # Small groups (e.g. some race groups in small states) are suppressed
    # most often. This motivates our "reliable rows" analysis.
    raw_ob = raw[raw["questionid"] == C.TARGET_QID].copy()
    raw_ob["missing"] = pd.to_numeric(raw_ob["data_value"], errors="coerce").isna()
    miss = (raw_ob.groupby("stratificationcategory1")["missing"].mean()
                  .sort_values(ascending=False))
    print("\n=== Share of obesity cells that are missing, by category ===")
    print((miss * 100).round(1).astype(str).add("%").to_string())

    # ------------------------------------------------------------------
    # 3. Figures
    # ------------------------------------------------------------------
    ob = df[df["qid"] == C.TARGET_QID]

    # 3a. Obesity over time for each subgroup category (average across
    #     states and values). A simple trend picture for the report intro.
    fig, ax = plt.subplots(figsize=(8, 5))
    for cat, g in ob.groupby("strat_cat"):
        g.groupby("year")["value"].mean().plot(ax=ax, marker="o", label=cat)
    ax.set_xlabel("Year")
    ax.set_ylabel("Adult obesity (%), mean across states")
    ax.set_title("Obesity over time by subgroup category")
    ax.legend(title="Category", fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "eda_obesity_trend_by_category.png", dpi=200)
    plt.close(fig)

    # 3b. Distribution of 2-year changes in obesity. Shows how small most
    #     changes are, which is why "last value" is a hard baseline.
    ob_w = ob.pivot_table(index="subgroup_id", columns="year", values="value")
    changes = (ob_w.shift(-C.HORIZON, axis=1) - ob_w).stack()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(changes, bins=60, color="#4C72B0")
    ax.axvline(C.RISE_THRESHOLD_PP, color="black", linestyle="--",
               label=f"+{C.RISE_THRESHOLD_PP:g} pp threshold")
    ax.set_xlabel(f"Change in obesity over {C.HORIZON} years (percentage points)")
    ax.set_ylabel("Number of subgroup-years")
    ax.set_title(f"Most {C.HORIZON}-year changes are small")
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "eda_two_year_change_hist.png", dpi=200)
    plt.close(fig)

    share_rise = (changes >= C.RISE_THRESHOLD_PP).mean()
    print(f"\nShare of subgroup-years with a rise of >= {C.RISE_THRESHOLD_PP:g} pp: "
          f"{share_rise:.1%}  (this is the positive rate for the classification task)")
    print(f"\nFigures saved in {C.FIG_DIR}")


if __name__ == "__main__":
    main()
