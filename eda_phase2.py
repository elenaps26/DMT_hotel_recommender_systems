"""
=============================================================================
PHASE 2: Exploratory Data Analysis — Expedia Hotel Recommender System
VU Data Mining Techniques 2026, Assignment 2
=============================================================================

PURPOSE
-------
This script performs a thorough EDA on the Expedia hotel search dataset.
Every section is designed to surface insights that directly feed into
feature engineering (Phase 3) and modeling (Phase 4).

The outputs are:
  • Console summaries (shape, dtypes, missing values, key statistics)
  • A folder of saved plots  →  plots/
  • Printed actionable takeaways at the end of each section

HOW TO RUN
----------
  1.  Place training_set_VU_DM.csv and test_set_VU_DM.csv in the same
      directory as this script (or update DATA_DIR below).
  2.  pip install pandas numpy matplotlib seaborn scipy
  3.  python eda_phase2.py

The script is intentionally linear (no Jupyter needed) so every team
member can reproduce results with a single command.
=============================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=1.1)

# ── Configuration ──────────────────────────────────────────────────────────
DATA_DIR = "datasets/"  # change if your CSVs live elsewhere
TRAIN_FILE = os.path.join(DATA_DIR, "training_set_VU_DM.csv")
TEST_FILE  = os.path.join(DATA_DIR, "test_set_VU_DM.csv")
PLOT_DIR   = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# Helper to save figures consistently
def savefig(name, fig=None):
    path = os.path.join(PLOT_DIR, f"{name}.png")
    (fig or plt.gcf()).savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"    → saved {path}")


###############################################################################
# 0. LOAD DATA
###############################################################################
print("=" * 72)
print("LOADING DATA")
print("=" * 72)

train = pd.read_csv(TRAIN_FILE)
test  = pd.read_csv(TEST_FILE)

print(f"Training set : {train.shape[0]:>10,} rows  × {train.shape[1]:>3} columns")
print(f"Test set     : {test.shape[0]:>10,} rows  × {test.shape[1]:>3} columns")

# Columns only in train (targets + position)
train_only = sorted(set(train.columns) - set(test.columns))
test_only  = sorted(set(test.columns) - set(train.columns))
print(f"\nColumns only in TRAIN: {train_only}")
print(f"Columns only in TEST : {test_only if test_only else 'none'}")


###############################################################################
# 1. SCHEMA OVERVIEW
###############################################################################
print("\n" + "=" * 72)
print("1. SCHEMA OVERVIEW — dtypes and first rows")
print("=" * 72)

print("\n--- Data types ---")
print(train.dtypes.to_string())

print("\n--- First 3 rows (transposed for readability) ---")
print(train.head(3).T.to_string())


###############################################################################
# 2. MISSING VALUES
###############################################################################
print("\n" + "=" * 72)
print("2. MISSING VALUE ANALYSIS")
print("=" * 72)
print("""
RATIONALE: Knowing which columns have missing data — and how much — is
critical before we decide on imputation strategies.  Columns with >50%
missing are candidates for 'missingness-as-a-feature' flags rather than
direct imputation.  We also compare train vs test missingness to check
for distribution shift.
""")

def missing_report(df, label):
    """Return a DataFrame with count and percentage of missing values."""
    n = len(df)
    miss = df.isnull().sum()
    pct  = (miss / n * 100).round(2)
    report = pd.DataFrame({"missing_count": miss, "missing_pct": pct})
    report = report[report.missing_count > 0].sort_values("missing_pct", ascending=False)
    report.index.name = "column"
    return report

train_miss = missing_report(train, "train")
test_miss  = missing_report(test, "test")

print("--- Training set — columns with missing values ---")
print(train_miss.to_string())

print("\n--- Test set — columns with missing values ---")
print(test_miss.to_string())

# Visualise missing-value percentages side by side
all_miss_cols = sorted(set(train_miss.index) | set(test_miss.index))
if all_miss_cols:
    fig, ax = plt.subplots(figsize=(10, max(4, len(all_miss_cols) * 0.45)))
    compare = pd.DataFrame({
        "train_%": train_miss.reindex(all_miss_cols)["missing_pct"].fillna(0),
        "test_%":  test_miss.reindex(all_miss_cols)["missing_pct"].fillna(0),
    }).sort_values("train_%")
    compare.plot.barh(ax=ax, color=["#4C72B0", "#DD8452"])
    ax.set_xlabel("% missing")
    ax.set_title("Missing values: train vs test")
    savefig("01_missing_values")

print("""
TAKEAWAY:
  • Competitor columns (comp1–comp8) are very sparse — treat missingness
    itself as a feature ('has_comp_info') and aggregate across competitors.
  • srch_query_affinity_score, orig_destination_distance, and
    visitor_hist_* columns are partially missing — create binary flags
    plus impute with median or a sentinel value (e.g. -1).
  • prop_location_score2 may be partially missing — same strategy.
""")


###############################################################################
# 3. TARGET VARIABLE ANALYSIS
###############################################################################
print("\n" + "=" * 72)
print("3. TARGET VARIABLE ANALYSIS")
print("=" * 72)
print("""
RATIONALE: Understanding the distribution of bookings vs clicks vs
ignores tells us how imbalanced the problem is and how to construct
the relevance labels for our ranker (5 = booked, 1 = clicked, 0 = ignored).
""")

# Construct relevance grade matching NDCG definition in the assignment
train["relevance"] = 0
train.loc[train["click_bool"] == 1, "relevance"] = 1
train.loc[train["booking_bool"] == 1, "relevance"] = 5

rel_counts = train["relevance"].value_counts().sort_index()
rel_pcts   = (rel_counts / len(train) * 100).round(2)

print("--- Relevance grade distribution ---")
for grade, cnt in rel_counts.items():
    print(f"  grade {grade}: {cnt:>10,}  ({rel_pcts[grade]:>5.2f}%)")

# Per-search statistics
search_stats = train.groupby("srch_id").agg(
    n_hotels   = ("prop_id", "count"),
    n_clicks   = ("click_bool", "sum"),
    n_bookings = ("booking_bool", "sum"),
).reset_index()

print(f"\n--- Per-search statistics ({search_stats.shape[0]:,} unique searches) ---")
print(search_stats[["n_hotels", "n_clicks", "n_bookings"]].describe().round(2).to_string())

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 3a: relevance distribution
rel_counts.plot.bar(ax=axes[0], color=["#999999", "#4C72B0", "#C44E52"])
axes[0].set_title("Relevance grade distribution")
axes[0].set_xlabel("Relevance (0 / 1 / 5)")
axes[0].set_ylabel("Count")
axes[0].tick_params(axis="x", rotation=0)

# 3b: hotels per search
search_stats["n_hotels"].clip(upper=50).hist(bins=40, ax=axes[1], color="#4C72B0", edgecolor="white")
axes[1].set_title("Hotels per search")
axes[1].set_xlabel("Number of hotels")
axes[1].axvline(search_stats["n_hotels"].median(), color="red", ls="--", label=f'median={search_stats["n_hotels"].median():.0f}')
axes[1].legend()

# 3c: bookings per search
search_stats["n_bookings"].value_counts().sort_index().plot.bar(ax=axes[2], color="#C44E52")
axes[2].set_title("Bookings per search")
axes[2].set_xlabel("Number of bookings")
axes[2].set_ylabel("Number of searches")
axes[2].tick_params(axis="x", rotation=0)

plt.tight_layout()
savefig("02_target_distribution")

print("""
TAKEAWAY:
  • The dataset is heavily imbalanced — the vast majority of hotels
    per search are ignored (relevance 0).
  • Most searches have 0 or 1 booking — this confirms we are ranking
    a small number of positives among many negatives.
  • The median number of hotels per search gives us the 'list length'
    we are re-ranking.
""")


###############################################################################
# 4. POSITION BIAS ANALYSIS
###############################################################################
print("\n" + "=" * 72)
print("4. POSITION BIAS ANALYSIS")
print("=" * 72)
print("""
RATIONALE: In the training data, 'position' is the rank Expedia
originally displayed to the user.  Users are far more likely to click
on top-ranked results regardless of hotel quality.  If we naively train
on this data, the model learns Expedia's ranking, not true user
preference.  We MUST understand and handle this bias.
""")

if "position" in train.columns:
    pos_stats = train.groupby("position").agg(
        ctr  = ("click_bool", "mean"),
        book = ("booking_bool", "mean"),
        count= ("click_bool", "size"),
    ).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # CTR by position
    axes[0].plot(pos_stats["position"], pos_stats["ctr"], "o-", markersize=3, color="#4C72B0")
    axes[0].set_xlabel("Display position")
    axes[0].set_ylabel("Click-through rate")
    axes[0].set_title("CTR by display position")
    axes[0].set_xlim(0, 50)

    # Booking rate by position
    axes[1].plot(pos_stats["position"], pos_stats["book"], "o-", markersize=3, color="#C44E52")
    axes[1].set_xlabel("Display position")
    axes[1].set_ylabel("Booking rate")
    axes[1].set_title("Booking rate by display position")
    axes[1].set_xlim(0, 50)

    plt.tight_layout()
    savefig("03_position_bias")

    print(f"  CTR at position 1:  {pos_stats.loc[pos_stats.position==1, 'ctr'].values[0]:.4f}")
    print(f"  CTR at position 10: {pos_stats.loc[pos_stats.position==10, 'ctr'].values[0]:.4f}")
    print(f"  CTR at position 30: {pos_stats.loc[pos_stats.position==30, 'ctr'].values[0]:.4f}")

print("""
TAKEAWAY:
  • CTR decays sharply with position — classic presentation bias.
  • Position is NOT available in the test set, so we cannot use it as
    a feature at prediction time.
  • Strategies for Phase 3: (a) drop 'position' entirely; (b) use
    inverse-position-propensity weighting during training; (c) train
    only on booked items (booking is less position-biased than clicking).
  • We will also examine whether 'random_bool' (Expedia's random
    experiment flag) helps us get unbiased estimates.
""")


###############################################################################
# 5. RANDOM_BOOL — NATURAL EXPERIMENT
###############################################################################
print("\n" + "=" * 72)
print("5. RANDOM_BOOL ANALYSIS (Expedia's randomisation experiment)")
print("=" * 72)
print("""
RATIONALE: When random_bool == 1, Expedia randomised the display order
instead of using its production algorithm.  These rows give us unbiased
click/book signals because position is independent of hotel quality.
We can use this subset for debiased training or for calibrating
position-bias corrections.
""")

if "random_bool" in train.columns:
    rand_summary = train.groupby("random_bool").agg(
        n_rows    = ("srch_id", "size"),
        n_searches= ("srch_id", "nunique"),
        avg_ctr   = ("click_bool", "mean"),
        avg_book  = ("booking_bool", "mean"),
    )
    print(rand_summary.to_string())

    # Position bias in random vs non-random
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for i, (rb, label, color) in enumerate([(0, "Non-random", "#4C72B0"), (1, "Random", "#C44E52")]):
        subset = train[train.random_bool == rb].groupby("position")["click_bool"].mean()
        axes[0].plot(subset.index, subset.values, label=label, color=color, alpha=0.8)
        subset_b = train[train.random_bool == rb].groupby("position")["booking_bool"].mean()
        axes[1].plot(subset_b.index, subset_b.values, label=label, color=color, alpha=0.8)

    axes[0].set_xlim(0, 40); axes[0].set_title("CTR by position"); axes[0].legend()
    axes[0].set_xlabel("Position"); axes[0].set_ylabel("CTR")
    axes[1].set_xlim(0, 40); axes[1].set_title("Booking rate by position"); axes[1].legend()
    axes[1].set_xlabel("Position"); axes[1].set_ylabel("Booking rate")
    plt.tight_layout()
    savefig("04_random_bool_position_bias")

print("""
TAKEAWAY:
  • In the random subset, position bias should be much flatter — if it
    is, we can train debiased models on random_bool == 1 rows.
  • Trade-off: the random subset is smaller, so we lose data.  An
    alternative is to use the random subset to *estimate* propensity
    scores and re-weight the full dataset.
""")


###############################################################################
# 6. PRICE ANALYSIS
###############################################################################
print("\n" + "=" * 72)
print("6. PRICE ANALYSIS")
print("=" * 72)
print("""
RATIONALE: Price is typically one of the strongest predictors.  But raw
price alone is misleading — a $200 hotel in NYC is cheap, the same
price in rural Thailand is expensive.  What matters is *relative* price
within a search.  We explore both raw and relative price here.
""")

# 6a: Raw price distribution
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

# log-scale histogram of price
train["price_usd"].clip(upper=1000).hist(bins=80, ax=axes[0], color="#4C72B0", edgecolor="white")
axes[0].set_title("price_usd distribution (clipped at 1000)")
axes[0].set_xlabel("Price (USD)")

# 6b: Price by relevance
train.boxplot(column="price_usd", by="relevance", ax=axes[1],
              showfliers=False, patch_artist=True,
              boxprops=dict(facecolor="#4C72B0", alpha=0.6))
axes[1].set_title("Price by relevance grade")
axes[1].set_xlabel("Relevance (0=ignored, 1=click, 5=booked)")
axes[1].set_ylabel("Price (USD)")
plt.suptitle("")  # remove auto-title from boxplot

# 6c: Relative price — compute price rank and price vs search mean
search_price_mean = train.groupby("srch_id")["price_usd"].transform("mean")
train["price_diff_from_mean"] = train["price_usd"] - search_price_mean

for rel, color, label in [(0, "#999999", "ignored"), (1, "#4C72B0", "clicked"), (5, "#C44E52", "booked")]:
    subset = train.loc[train.relevance == rel, "price_diff_from_mean"].clip(-200, 200)
    axes[2].hist(subset, bins=80, alpha=0.5, color=color, label=label, density=True)
axes[2].set_title("Price difference from search mean")
axes[2].set_xlabel("price_usd − mean(price in search)")
axes[2].legend()

plt.tight_layout()
savefig("05_price_analysis")

# Summary stats
print("--- Mean price by relevance ---")
print(train.groupby("relevance")["price_usd"].agg(["mean", "median", "std"]).round(2).to_string())

print("\n--- Mean price_diff_from_mean by relevance ---")
print(train.groupby("relevance")["price_diff_from_mean"].agg(["mean", "median"]).round(2).to_string())

print("""
TAKEAWAY:
  • Booked hotels tend to be *cheaper than the search average* —
    price_diff_from_mean is a powerful feature to engineer.
  • Also engineer: price_rank_in_search, price_vs_median_in_search.
  • Watch out for extreme outliers in price — consider log-transforming
    or winsorising.
""")


###############################################################################
# 7. STAR RATING & REVIEW SCORE
###############################################################################
print("\n" + "=" * 72)
print("7. STAR RATING & REVIEW SCORE ANALYSIS")
print("=" * 72)
print("""
RATIONALE: These are key quality signals.  We want to see whether
higher-quality hotels are booked more, and whether the *relative*
quality within a search matters (e.g. 'best-rated hotel in the search').
""")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# 7a: Star rating distribution by relevance
for rel, color, label in [(0, "#999999", "ignored"), (1, "#4C72B0", "clicked"), (5, "#C44E52", "booked")]:
    d = train.loc[train.relevance == rel, "prop_starrating"]
    d.value_counts(normalize=True).sort_index().plot(ax=axes[0], marker="o", color=color, label=label)
axes[0].set_title("Star rating distribution by relevance")
axes[0].set_xlabel("Star rating")
axes[0].set_ylabel("Proportion")
axes[0].legend()

# 7b: Review score distribution by relevance
for rel, color, label in [(0, "#999999", "ignored"), (1, "#4C72B0", "clicked"), (5, "#C44E52", "booked")]:
    d = train.loc[train.relevance == rel, "prop_review_score"].dropna()
    axes[1].hist(d, bins=20, alpha=0.5, color=color, label=label, density=True)
axes[1].set_title("Review score distribution by relevance")
axes[1].set_xlabel("prop_review_score")
axes[1].legend()

# 7c: Booking rate by star rating
sr_book = train.groupby("prop_starrating")["booking_bool"].mean()
sr_book.plot.bar(ax=axes[2], color="#C44E52", edgecolor="white")
axes[2].set_title("Booking rate by star rating")
axes[2].set_ylabel("Booking rate")
axes[2].set_xlabel("Star rating")
axes[2].tick_params(axis="x", rotation=0)

plt.tight_layout()
savefig("06_star_rating_review_score")

# Relative star rating within search
search_star_mean = train.groupby("srch_id")["prop_starrating"].transform("mean")
train["star_diff_from_mean"] = train["prop_starrating"] - search_star_mean

print("--- Mean star_diff_from_mean by relevance ---")
print(train.groupby("relevance")["star_diff_from_mean"].mean().round(4).to_string())

print("""
TAKEAWAY:
  • Higher-rated hotels are more likely to be booked, but the effect
    is not linear (e.g. 3-star may outperform 2-star more than 5-star
    outperforms 4-star — depends on the search context).
  • Relative star rating (star_diff_from_mean) is a better predictor
    than absolute star rating — engineer this in Phase 3.
  • Same logic applies to review scores.
""")


###############################################################################
# 8. LOCATION SCORES
###############################################################################
print("\n" + "=" * 72)
print("8. LOCATION SCORE ANALYSIS")
print("=" * 72)
print("""
RATIONALE: prop_location_score1 and prop_location_score2 capture how
desirable the hotel's location is.  Score2 is partially missing and
may use a different scale.  Both are typically strong predictors.
""")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for i, col in enumerate(["prop_location_score1", "prop_location_score2"]):
    for rel, color, label in [(0, "#999999", "ignored"), (1, "#4C72B0", "clicked"), (5, "#C44E52", "booked")]:
        d = train.loc[train.relevance == rel, col].dropna()
        if len(d) > 0:
            axes[i].hist(d, bins=50, alpha=0.45, color=color, label=label, density=True)
    axes[i].set_title(f"{col} by relevance")
    axes[i].set_xlabel(col)
    axes[i].legend()

plt.tight_layout()
savefig("07_location_scores")

for col in ["prop_location_score1", "prop_location_score2"]:
    print(f"\n--- {col}: mean by relevance ---")
    print(train.groupby("relevance")[col].mean().round(4).to_string())

print("""
TAKEAWAY:
  • Both location scores are positively correlated with booking.
  • prop_location_score2 has missing values — create a flag
    'has_location_score2' and impute missing with 0 or median.
  • Consider relative location score within the search as a feature.
""")


###############################################################################
# 9. COMPETITOR ANALYSIS
###############################################################################
print("\n" + "=" * 72)
print("9. COMPETITOR COLUMNS ANALYSIS")
print("=" * 72)
print("""
RATIONALE: comp1_rate through comp8_rate indicate whether Expedia's
price is lower/higher/same as 8 competitors.  These are VERY sparse
(often >90% missing) but may carry signal.  We explore whether having
competitor info at all is predictive, and whether being cheaper matters.
""")

comp_rate_cols = [f"comp{i}_rate" for i in range(1, 9)]
comp_inv_cols  = [f"comp{i}_inv"  for i in range(1, 9)]
comp_diff_cols = [f"comp{i}_rate_percent_diff" for i in range(1, 9)]

# How many competitor slots have data per row?
existing_comp_cols = [c for c in comp_rate_cols if c in train.columns]
if existing_comp_cols:
    train["n_comp_available"] = train[existing_comp_cols].notna().sum(axis=1)

    # Aggregate: how many competitors is Expedia cheaper than?
    # Data dictionary: +1 = Expedia lower price, 0 = same, -1 = Expedia higher price.
    train["n_comp_expedia_cheaper"] = 0
    train["n_comp_expedia_more_expensive"] = 0
    for col in existing_comp_cols:
        train["n_comp_expedia_cheaper"] += (train[col] == 1).astype(int)
        train["n_comp_expedia_more_expensive"] += (train[col] == -1).astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 9a: n_comp_available by relevance
    for rel, color, label in [(0, "#999999", "ignored"), (1, "#4C72B0", "clicked"), (5, "#C44E52", "booked")]:
        d = train.loc[train.relevance == rel, "n_comp_available"]
        d.value_counts(normalize=True).sort_index().plot(ax=axes[0], marker="o", color=color, label=label)
    axes[0].set_title("# competitor slots with data")
    axes[0].set_xlabel("n_comp_available")
    axes[0].set_ylabel("Proportion")
    axes[0].legend()

    # 9b: n_comp_expedia_cheaper vs booking rate
    book_by_cheaper = train.groupby("n_comp_expedia_cheaper")["booking_bool"].mean()
    book_by_cheaper.plot.bar(ax=axes[1], color="#C44E52", edgecolor="white")
    axes[1].set_title("Booking rate by # competitors Expedia is cheaper than")
    axes[1].set_ylabel("Booking rate")
    axes[1].set_xlabel("n_comp_expedia_cheaper")
    axes[1].tick_params(axis="x", rotation=0)

    plt.tight_layout()
    savefig("08_competitor_analysis")

    print(f"  Booking rate when Expedia cheaper than 0 competitors: "
          f"{train.loc[train.n_comp_expedia_cheaper==0, 'booking_bool'].mean():.4f}")
    max_comp = train.n_comp_expedia_cheaper.max()
    print(f"  Booking rate when Expedia cheaper than {max_comp} competitors: "
          f"{train.loc[train.n_comp_expedia_cheaper==max_comp, 'booking_bool'].mean():.4f}")

print("""
TAKEAWAY:
  • Individual competitor columns are too sparse to use directly.
  • Aggregate them: n_comp_available, n_comp_expedia_cheaper,
    n_comp_expedia_more_expensive,
    n_comp_with_inventory, mean_rate_percent_diff (across available
    competitors).
  • 'Has any competitor info at all' is itself a useful binary feature.
""")


###############################################################################
# 10. SEARCH CONTEXT FEATURES
###############################################################################
print("\n" + "=" * 72)
print("10. SEARCH CONTEXT FEATURES (user/trip characteristics)")
print("=" * 72)
print("""
RATIONALE: Features like length of stay, booking window, number of
adults/children, and Saturday-night stay distinguish business travellers
from families.  These segments may have very different booking patterns.
This also sets up the bias analysis in Phase 6 (business vs family).
""")

context_cols = [
    "srch_length_of_stay", "srch_booking_window",
    "srch_adults_count", "srch_children_count",
    "srch_room_count", "srch_saturday_night_bool",
]

print("--- Distributions of search context features ---")
for col in context_cols:
    if col in train.columns:
        print(f"\n  {col}:")
        print(f"    mean={train[col].mean():.2f}  median={train[col].median():.2f}  "
              f"min={train[col].min()}  max={train[col].max()}")

# Segment: family (children > 0) vs non-family
train["is_family"] = (train["srch_children_count"] > 0).astype(int)

# Segment: business proxy (1 adult, 0 children, no saturday night, short stay)
train["is_business_proxy"] = (
    (train["srch_adults_count"] == 1) &
    (train["srch_children_count"] == 0) &
    (train["srch_saturday_night_bool"] == 0) &
    (train["srch_length_of_stay"] <= 2)
).astype(int)

fig, axes = plt.subplots(2, 3, figsize=(16, 9))

# 10a: Length of stay by relevance
train.boxplot(column="srch_length_of_stay", by="relevance", ax=axes[0, 0],
              showfliers=False, patch_artist=True,
              boxprops=dict(facecolor="#4C72B0", alpha=0.5))
axes[0, 0].set_title("Length of stay by relevance")
plt.suptitle("")

# 10b: Booking window by relevance
train.boxplot(column="srch_booking_window", by="relevance", ax=axes[0, 1],
              showfliers=False, patch_artist=True,
              boxprops=dict(facecolor="#4C72B0", alpha=0.5))
axes[0, 1].set_title("Booking window by relevance")
plt.suptitle("")

# 10c: Saturday night
sat_book = train.groupby("srch_saturday_night_bool")["booking_bool"].mean()
sat_book.plot.bar(ax=axes[0, 2], color="#C44E52", edgecolor="white")
axes[0, 2].set_title("Booking rate by Saturday night")
axes[0, 2].set_xlabel("srch_saturday_night_bool")
axes[0, 2].tick_params(axis="x", rotation=0)

# 10d: Family vs non-family booking rate
fam_book = train.groupby("is_family")["booking_bool"].mean()
fam_book.index = ["Non-family", "Family"]
fam_book.plot.bar(ax=axes[1, 0], color="#4C72B0", edgecolor="white")
axes[1, 0].set_title("Booking rate: family vs non-family")
axes[1, 0].tick_params(axis="x", rotation=0)

# 10e: Business vs non-business booking rate
biz_book = train.groupby("is_business_proxy")["booking_bool"].mean()
biz_book.index = ["Non-business", "Business proxy"]
biz_book.plot.bar(ax=axes[1, 1], color="#DD8452", edgecolor="white")
axes[1, 1].set_title("Booking rate: business proxy vs rest")
axes[1, 1].tick_params(axis="x", rotation=0)

# 10f: Children count distribution
train["srch_children_count"].clip(upper=5).value_counts().sort_index().plot.bar(
    ax=axes[1, 2], color="#4C72B0", edgecolor="white")
axes[1, 2].set_title("Distribution of children count")
axes[1, 2].set_xlabel("srch_children_count (clipped at 5)")
axes[1, 2].tick_params(axis="x", rotation=0)

plt.tight_layout()
savefig("09_search_context")

print(f"\n  Family searches:   {train.is_family.mean()*100:.1f}%")
print(f"  Business searches: {train.is_business_proxy.mean()*100:.1f}%")

print("""
TAKEAWAY:
  • Business and family travellers show different booking rates and
    likely prefer different hotel attributes.
  • is_family and is_business_proxy are useful features AND define the
    user groups for the bias analysis in Phase 6.
  • Booking window (days until check-in) may interact with price
    sensitivity — explore this cross-feature in Phase 3.
""")


###############################################################################
# 11. VISITOR HISTORY FEATURES
###############################################################################
print("\n" + "=" * 72)
print("11. VISITOR HISTORY FEATURES")
print("=" * 72)
print("""
RATIONALE: visitor_hist_starrating and visitor_hist_adr_usd capture the
user's past booking behaviour.  These are partially missing (new users
have no history).  Where available, they can be very predictive —
people tend to book similar quality/price hotels repeatedly.
""")

hist_cols = ["visitor_hist_starrating", "visitor_hist_adr_usd"]
for col in hist_cols:
    if col in train.columns:
        available = train[col].notna().mean() * 100
        print(f"  {col}: {available:.1f}% available")
        print(f"    mean={train[col].mean():.2f}  median={train[col].median():.2f}")

# Feature idea: difference between hotel star and visitor's historical star
if "visitor_hist_starrating" in train.columns:
    train["star_diff_vs_history"] = train["prop_starrating"] - train["visitor_hist_starrating"]

    fig, ax = plt.subplots(figsize=(8, 4))
    for rel, color, label in [(0, "#999999", "ignored"), (1, "#4C72B0", "clicked"), (5, "#C44E52", "booked")]:
        d = train.loc[train.relevance == rel, "star_diff_vs_history"].dropna()
        if len(d) > 0:
            ax.hist(d, bins=30, alpha=0.5, color=color, label=label, density=True)
    ax.set_title("Hotel star − visitor's historical star preference")
    ax.set_xlabel("star_diff_vs_history")
    ax.legend()
    plt.tight_layout()
    savefig("10_visitor_history")

print("""
TAKEAWAY:
  • Users tend to book hotels near their historical star rating —
    star_diff_vs_history near 0 is more likely to be booked.
  • Similarly engineer: price_diff_vs_visitor_hist_adr (hotel price
    minus the user's usual spend).
  • Where history is missing, impute with the population median
    or flag as 'new_user'.
""")


###############################################################################
# 12. TEMPORAL FEATURES
###############################################################################
print("\n" + "=" * 72)
print("12. TEMPORAL FEATURES")
print("=" * 72)
print("""
RATIONALE: The date_time of the search may encode seasonal patterns
(e.g. summer holiday bookings differ from winter ones), day-of-week
effects (weekend browsing vs weekday business booking), and time-of-day
effects.  Also important for train/test splitting strategy.
""")

if "date_time" in train.columns:
    train["date_time_parsed"] = pd.to_datetime(train["date_time"], errors="coerce")
    train["search_month"]     = train["date_time_parsed"].dt.month
    train["search_dayofweek"] = train["date_time_parsed"].dt.dayofweek  # 0=Mon
    train["search_hour"]      = train["date_time_parsed"].dt.hour

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    # 12a: Booking rate by month
    train.groupby("search_month")["booking_bool"].mean().plot(
        ax=axes[0], marker="o", color="#C44E52")
    axes[0].set_title("Booking rate by month")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Booking rate")

    # 12b: Booking rate by day of week
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_book = train.groupby("search_dayofweek")["booking_bool"].mean()
    dow_book.index = [dow_labels[i] for i in dow_book.index]
    dow_book.plot.bar(ax=axes[1], color="#4C72B0", edgecolor="white")
    axes[1].set_title("Booking rate by day of week")
    axes[1].tick_params(axis="x", rotation=45)

    # 12c: Search volume over time (to understand train/test split)
    daily_vol = train.groupby(train["date_time_parsed"].dt.date).size()
    axes[2].plot(daily_vol.index, daily_vol.values, color="#4C72B0", alpha=0.7)
    axes[2].set_title("Search volume over time")
    axes[2].set_xlabel("Date")
    axes[2].set_ylabel("Number of rows")
    axes[2].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    savefig("11_temporal_features")

    print(f"  Date range: {train.date_time_parsed.min()} to {train.date_time_parsed.max()}")
    print(f"  Most active month:  {train.search_month.mode().values[0]}")
    print(f"  Most active weekday: {dow_labels[train.search_dayofweek.mode().values[0]]}")

print("""
TAKEAWAY:
  • Extract month, day_of_week, hour as features.
  • Use the time range to decide a temporal train/validation split
    (e.g. last 20% of dates as validation) — this avoids leakage from
    aggregate features computed on future data.
  • Seasonality may interact with destination — explore if needed.
""")


###############################################################################
# 13. CORRELATION HEATMAP — KEY NUMERIC FEATURES
###############################################################################
print("\n" + "=" * 72)
print("13. FEATURE CORRELATIONS")
print("=" * 72)
print("""
RATIONALE: A correlation matrix between key features and the target
helps identify the most promising predictors and spots redundancies.
We use Spearman rank correlation since relationships may not be linear.
""")

corr_cols = [
    "price_usd", "prop_starrating", "prop_review_score",
    "prop_location_score1", "prop_location_score2",
    "prop_brand_bool", "promotion_flag",
    "srch_length_of_stay", "srch_booking_window",
    "srch_adults_count", "srch_children_count",
    "price_diff_from_mean", "star_diff_from_mean",
    "booking_bool", "click_bool",
]
corr_cols = [c for c in corr_cols if c in train.columns]

corr_matrix = train[corr_cols].corr(method="spearman")

fig, ax = plt.subplots(figsize=(12, 10))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-0.3, vmax=0.3, ax=ax, square=True,
            linewidths=0.5)
ax.set_title("Spearman correlations — key features vs targets")
plt.tight_layout()
savefig("12_correlation_heatmap")

# Print top correlations with booking_bool
if "booking_bool" in corr_matrix.columns:
    book_corr = corr_matrix["booking_bool"].drop(["booking_bool", "click_bool"], errors="ignore")
    book_corr = book_corr.abs().sort_values(ascending=False)
    print("--- Top correlations with booking_bool (absolute Spearman) ---")
    for feat, val in book_corr.items():
        direction = "+" if corr_matrix.loc[feat, "booking_bool"] > 0 else "-"
        print(f"  {direction} {feat:<30s}  |ρ| = {val:.4f}")

print("""
TAKEAWAY:
  • Features with the highest |correlation| to booking are your first
    candidates for the model.
  • price_diff_from_mean and star_diff_from_mean (the *relative*
    features we computed) often dominate the raw features — this
    validates the within-search normalization strategy.
  • Low-correlation features aren't necessarily useless in a tree-based
    model (interactions matter), but this gives a good starting ranking.
""")


###############################################################################
# 14. TRAIN vs TEST DISTRIBUTION COMPARISON
###############################################################################
print("\n" + "=" * 72)
print("14. TRAIN vs TEST DISTRIBUTION COMPARISON")
print("=" * 72)
print("""
RATIONALE: If key feature distributions differ between train and test,
our model may not generalise.  We check a few critical columns.
""")

compare_cols = [
    "price_usd", "prop_starrating", "prop_review_score",
    "prop_location_score1", "srch_length_of_stay",
    "srch_booking_window", "srch_adults_count", "srch_children_count",
]
compare_cols = [c for c in compare_cols if c in train.columns and c in test.columns]

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()

for i, col in enumerate(compare_cols[:8]):
    ax = axes[i]
    # Use overlapping histograms
    train_data = train[col].dropna()
    test_data = test[col].dropna()
    print(f"  Plotting {col}: train has {len(train_data):,} values, test has {len(test_data):,} values")
    bins = np.histogram_bin_edges(
        pd.concat([train_data, test_data]), bins=40
    ) if len(train_data) > 0 and len(test_data) > 0 else np.histogram_bin_edges(
        pd.concat([train_data, test_data]) if len(train_data) > 0 or len(test_data) > 0 else pd.Series([0, 1]), bins=40
    )
    # Plot test as step line (more visible), train as filled bars
    # seems like distribution is exactly the same
    if len(test_data) > 0:
        ax.hist(test_data, bins=bins, alpha=0.7, density=True,
                color="#DD8452", label="test", histtype='step', linewidth=2)
    if len(train_data) > 0:
        ax.hist(train_data, bins=bins, alpha=0.5, density=True,
                color="#4C72B0", label="train")
    print(f"    Plotted {col}: test {'yes' if len(test_data) > 0 else 'no'}, train {'yes' if len(train_data) > 0 else 'no'}")
    ax.set_title(col, fontsize=10)
    ax.legend(fontsize=8)

# Hide any unused subplots
for j in range(len(compare_cols), len(axes)):
    axes[j].set_visible(False)

plt.suptitle("Train vs Test distributions", y=1.01)
plt.tight_layout()
savefig("13_train_vs_test_distributions")

# KS test for distribution shift
print("--- Kolmogorov–Smirnov test (train vs test) ---")
for col in compare_cols:
    s1 = train[col].dropna().values
    s2 = test[col].dropna().values
    ks_stat, p_val = stats.ks_2samp(s1, s2)
    flag = " ⚠️  SHIFT" if p_val < 0.001 else ""
    print(f"  {col:<30s}  KS={ks_stat:.4f}  p={p_val:.4e}{flag}")

print("""
TAKEAWAY:
  • Small distribution differences are normal (different time periods).
  • Large shifts (flagged above) warn us to avoid features that are
    time-dependent or to use robust transformations.
  • If price distributions differ, relative-within-search features
    are even more important (they're invariant to global price shifts).
""")
# very small distribution shift, you don't even see it on the plots

###############################################################################
# 15. SUMMARY OF KEY FINDINGS & FEATURE ENGINEERING ROADMAP
###############################################################################
print("\n" + "=" * 72)
print("15. EDA SUMMARY — ACTIONABLE FINDINGS FOR PHASE 3 & 4")
print("=" * 72)
print("""
┌─────────────────────────────────────────────────────────────────────────┐
│  FINDING                              │  ACTION FOR PHASE 3            │
├───────────────────────────────────────┼────────────────────────────────┤
│ 1. Heavy class imbalance (few books)  │ Use ranking loss (LambdaMART)  │
│                                       │ not classification loss        │
│                                       │                                │
│ 2. Strong position bias               │ Do NOT use position as feature │
│                                       │ Use inverse propensity weights │
│                                       │ or train on random_bool subset │
│                                       │                                │
│ 3. Relative price >> absolute price   │ Engineer: price_diff_from_mean │
│                                       │ price_rank_in_search           │
│                                       │                                │
│ 4. Relative star/review important     │ Engineer: star_diff_from_mean  │
│                                       │ review_diff_from_mean          │
│                                       │                                │
│ 5. Competitor cols very sparse        │ Aggregate: competitor price    │
│                                       │ position counts,               │
│                                       │ n_comp_available, has_comp_any │
│                                       │                                │
│ 6. Location scores predictive         │ Keep as-is + relative version  │
│                                       │ Flag missing score2            │
│                                       │                                │
│ 7. Visitor history partially avail.   │ star_diff_vs_history,          │
│                                       │ price_diff_vs_history,         │
│                                       │ is_new_user flag               │
│                                       │                                │
│ 8. Family vs business segments        │ is_family, is_business_proxy   │
│                                       │ as features AND bias-analysis  │
│                                       │ groups                         │
│                                       │                                │
│ 9. Temporal patterns exist            │ month, day_of_week, hour       │
│                                       │ Use temporal split for val set │
│                                       │                                │
│10. Train/test distributions similar   │ Relative features are robust   │
│    but check for minor shifts         │ to distribution shift          │
└─────────────────────────────────────────────────────────────────────────┘
""")


###############################################################################
# CLEANUP temporary columns (so this script doesn't pollute your data)
###############################################################################
temp_cols = [
    "relevance", "price_diff_from_mean", "star_diff_from_mean",
    "n_comp_available", "n_comp_expedia_cheaper",
    "n_comp_expedia_more_expensive", "is_family",
    "is_business_proxy", "star_diff_vs_history",
    "date_time_parsed", "search_month", "search_dayofweek", "search_hour",
]
train.drop(columns=[c for c in temp_cols if c in train.columns], inplace=True)

print("\n✅  EDA complete. All plots saved to:", os.path.abspath(PLOT_DIR))
print("    Next step: Phase 3 — Feature Engineering & Data Preparation")
