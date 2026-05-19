"""
=============================================================================
PHASE 3: DATA PREPARATION & FEATURE ENGINEERING — Expedia Hotel Ranker
VU Data Mining Techniques 2026, Assignment 2 · Group 145
=============================================================================

PURPOSE
-------
Comprehensive feature engineering for the learning-to-rank hotel task.
Starting from raw Expedia search logs, this module builds ~130 model-ready
features grouped by type:

  • Target variable       — NDCG relevance grades (0=ignored, 1=click, 5=booked)
  • Date/time             — temporal search signals + bucketed planning-horizon features
  • Market & country      — domestic travel flag, log-distance, long-haul indicator
  • Interaction           — value-for-money, deal detection, trip-type proxies
  • Within-search relative— price/star/review/location ranks within each query (most powerful)
  • Search context        — list-length, data-completeness score
  • Competitor aggregates — compressed from 8 × 3 sparse comp columns
  • Missing indicators    — binary flags for nullable columns + leak-free imputation
  • Target-encoded IDs    — site_id / prop_country_id / visitor_country smoothed booking rates
  • Position bias         — inverse propensity weights (used as sample weights, NOT features)
  • Historical aggregates — Laplace-smoothed property and destination booking rates

REPORT NOTES (for the Data Preparation section)
-------------------------------------------------
The most important design decisions for the report are:

  1. Within-search relative features dominate in LTR tasks.
     Raw price_usd says nothing without knowing what the other hotels in the
     same search cost.  price_rank_asc, star_diff_from_mean, etc. are invariant
     to absolute level shifts between searches and between train/test time
     periods — this is why they generalise well.

  2. Temporal train/validation split on raw rows before feature engineering.
     Splitting by date_time (80% earlier, 20% later) mirrors deployment:
     the model is trained on past observations and evaluated on future ones.
     Target encodings, smoothed aggregates, imputation stats, and position
     propensities are fitted only on the raw training split for local
     validation. For final Kaggle submission, fitting these statistics on all
     training rows is correct because no validation score is estimated there.

  3. Leak-free imputation.
     All fill values (medians, 5th-percentile for affinity score) are computed
     from train_df only via fit_imputation_stats() and then applied to test.
     This was a bug in the initial version where test data influenced its own
     imputation.

  4. Position bias: propensity weights, not features.
     The EDA showed strong position bias (position 1 gets far more clicks than
     position 10 regardless of hotel quality).  We compute inverse-propensity
     weights (1 / P(click | position)) from training data and pass them as
     sample_weight to LightGBM — this down-weights clicks that were likely
     caused by position rather than genuine preference.  Position columns are
     intentionally EXCLUDED from FEATURE_COLS because position is unavailable
     at test time.

  5. Target encoding for nominal IDs.
     site_id / prop_country_id / visitor_location_country_id are nominal: the
     numeric magnitude is meaningless for tree splits.  We replace each with
     its Laplace-smoothed booking rate, computed on train only.

BUGS FIXED
----------
  • Imputation leakage: test data was imputing with its own median (fixed via
    fit_imputation_stats computed on train only).
  • Position features crash at submission: position_bucket / position_inverse_
    propensity existed in train_fe but not test_fe, causing KeyError when
    calling test_fe[FEATURE_COLS].  Fixed by NaN-filling those columns in test.
  • affinity_rank_in_search removed: 94% NaN, adds nothing over the raw score.

USAGE
-----
    from feature_engineering_phase3 import build_phase3_features, train_val_split

    train = pd.read_csv("datasets/training_set_VU_DM.csv")
    test  = pd.read_csv("datasets/test_set_VU_DM.csv")

    # Leakage-free local validation: split raw rows first, then fit feature
    # statistics only on the raw training split and apply them to validation.
    train_raw_split, val_raw_split = temporal_split_raw(train, split_ratio=0.8)
    train_split, val_split, stats = build_phase3_features(train_raw_split, val_raw_split)

    # Final Kaggle submission: fit feature statistics on all training rows.
    train_fe_full, test_fe, final_stats = build_phase3_features(train, test)

    # In Phase 4, exclude position columns and raw ID columns from FEATURE_COLS:
    EXCLUDE_COLS = {
        "srch_id", "prop_id", "date_time", "booking_bool", "click_bool",
        "gross_booking_usd", "gross_bookings_usd", "position", "relevance",
        "search_date", "search_date_ordinal", "date_time_parsed",
        # position columns: used as sample_weight, not model features
        "position_bucket", "position_inverse_propensity", "position_log_inverse_propensity",
        # raw nominal IDs: replaced by target-encoded _te versions
        "site_id", "prop_country_id", "visitor_location_country_id",
    }
=============================================================================
"""

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ============================================================================
# 3.0  MEMORY OPTIMISATION
# ============================================================================

def reduce_mem_usage(df):
    """Downcast numeric columns to save memory."""
    for col in df.columns:
        col_type = df[col].dtype
        if col_type == object or isinstance(col_type, pd.CategoricalDtype):
            continue
        if "float" in str(col_type):
            df[col] = pd.to_numeric(df[col], downcast="float")
        elif "int" in str(col_type) and df[col].isnull().sum() == 0:
            df[col] = pd.to_numeric(df[col], downcast="integer")
    end_mem = df.memory_usage().sum() / 1024 ** 2
    print(f"  Mem usage: {end_mem:.2f} MB")
    return df


# ============================================================================
# 3.4  TARGET VARIABLE
# ============================================================================

def construct_relevance_target(df):
    """
    NDCG relevance grades: 5=booked, 1=clicked (not booked), 0=ignored.
    Matches the assignment's evaluation metric exactly.
    """
    relevance = pd.Series(0, index=df.index, dtype="int8")
    relevance.loc[df["click_bool"] == 1] = 1
    relevance.loc[df["booking_bool"] == 1] = 5
    return relevance


# ============================================================================
# 3.2  DATE / TIME FEATURES
# ============================================================================

def add_date_features(df):
    """
    Extract temporal signals from date_time.

    Rationale
    ---------
    search_month / search_dayofweek / search_hour
        Booking patterns are strongly seasonal (summer peaks) and vary by day
        and time of day (lunch-hour browsing vs midnight impulse booking).

    booking_window_bucket  (ordinal 0–4)
        Same-day bookers are fundamentally different from planners 3 months out.
        Linear 'days ahead' gives the tree splits too much granularity where it
        doesn't matter; bucketing captures the non-linear behaviour:
          0 = same day (0)  1 = 1-7 days  2 = 8-30 days
          3 = 31-90 days    4 = 91+ days

    length_of_stay_bucket  (ordinal 0–3)
        One-night stays (city breaks, business trips) convert differently from
        week-long holidays.  Bucketing collapses the long tail of rare lengths.
          0 = 1 night  1 = 2-3 nights  2 = 4-7 nights  3 = 8+ nights

    checkin_month  (approx)
        Month of the actual stay rather than the search date captures demand
        seasonality at the destination rather than the search origin.
    """
    if "date_time" not in df.columns:
        return df

    df = df.copy()
    dt = pd.to_datetime(df["date_time"], errors="coerce")
    df["date_time_parsed"]        = dt
    df["search_date"]             = dt.dt.date
    df["search_year"]             = dt.dt.year
    df["search_month"]            = dt.dt.month
    df["search_dayofweek"]        = dt.dt.dayofweek   # 0=Mon, 6=Sun
    df["search_hour"]             = dt.dt.hour
    df["search_is_weekend"]       = dt.dt.dayofweek.isin([5, 6]).astype("int8")
    df["search_is_business_hours"]= dt.dt.hour.between(9, 17).astype("int8")

    if "srch_booking_window" in df.columns:
        df["booking_window_bucket"] = pd.cut(
            df["srch_booking_window"],
            bins=[-1, 0, 7, 30, 90, 99999],
            labels=[0, 1, 2, 3, 4],
        ).astype("Int8")

    if "srch_length_of_stay" in df.columns:
        df["length_of_stay_bucket"] = pd.cut(
            df["srch_length_of_stay"],
            bins=[0, 1, 3, 7, 99999],
            labels=[0, 1, 2, 3],
        ).astype("Int8")

    if "srch_booking_window" in df.columns:
        # Use real date arithmetic instead of //30 approximation. Months are
        # 28-31 days; the approximation drifts by up to 5 days/year. This
        # also unlocks correct checkin_dayofweek and checkin_is_weekend.
        booking_window_safe = (
            pd.to_numeric(df["srch_booking_window"], errors="coerce")
              .fillna(0).clip(lower=0).astype("int32")
        )
        checkin_date = dt + pd.to_timedelta(booking_window_safe, unit="D")
        df["checkin_month"]       = checkin_date.dt.month.astype("Int8")
        df["checkin_dayofweek"]   = checkin_date.dt.dayofweek.astype("Int8")
        df["checkin_is_weekend"]  = checkin_date.dt.dayofweek.isin([5, 6]).astype("int8")

    return df


# ============================================================================
# 3.2  MARKET & COUNTRY FEATURES
# ============================================================================

def add_market_features(df):
    """
    Rationale
    ---------
    is_domestic  (visitor_country == hotel_country)
        Domestic travellers tend to book at different price points, have lower
        search uncertainty, and convert at a different rate than international
        travellers.  A single binary flag captures the main effect cheaply.

    log_orig_destination_distance
        Raw distance is heavily right-skewed (a few very long-haul trips).
        Log-transforming compresses the tail and gives tree splits more
        useful breakpoints across the distribution.

    is_long_haul  (distance > 3000 km)
        Coarse binary flag that separates continental from intercontinental
        trips, where booking windows and decision dynamics differ substantially.
    """
    df = df.copy()

    if "visitor_location_country_id" in df.columns and "prop_country_id" in df.columns:
        df["is_domestic"] = (
            df["visitor_location_country_id"] == df["prop_country_id"]
        ).astype("int8")

    if "orig_destination_distance" in df.columns:
        dist = df["orig_destination_distance"].clip(lower=0)
        df["log_orig_destination_distance"] = np.log1p(dist)
        df["is_long_haul"] = (dist > 3000).astype("int8")

    return df


# ============================================================================
# 3.2  WITHIN-SEARCH RELATIVE FEATURES  (most powerful group)
# ============================================================================

def add_search_relative_features(df):
    """
    Rationale
    ---------
    All features in this section are normalised within a search (srch_id),
    making them invariant to absolute level shifts between different searches
    and between train and test periods.

    price_rank_asc / is_cheapest_in_search
        Relative price rank is more predictive than absolute price because
        users compare hotels against each other, not against an external scale.

    star_rank_desc / is_best_rated_in_search
        Same argument for quality signals.

    review_rank_desc
        Separate from star rating because user reviews and official stars
        often disagree; their relative ranking captures different signal.

    location_score ranks
        Relative location desirability within the search result set.

    affinity_rank_in_search
        srch_query_affinity_score is a log-probability with a different
        baseline per search context.  Ranking within search normalises away
        the baseline and answers: "how much does this hotel match the user's
        internet search terms relative to other options shown?"

    deal_rank_in_search
        price_vs_historical_ratio varies in absolute terms (luxury hotels
        always have higher absolute prices).  Ranking within search answers:
        "is this the best deal relative to historical prices among hotels
        currently shown to the user?"  This is more actionable than the raw
        ratio because users compare across the result set.

    search_price_cv  (coefficient of variation)
        Std / mean of prices within a search.  A low CV means homogeneous
        options; high CV means a wide spread.  This affects how much the
        price rank signal matters — in a homogeneous search the cheapest
        hotel is only marginally different from the rest.
    """
    if "srch_id" not in df.columns:
        return df

    df = df.copy()
    sg = df.groupby("srch_id")

    # ── Price ──────────────────────────────────────────────────────────────
    if "price_usd" in df.columns:
        df["price_usd_clipped"] = df["price_usd"].clip(upper=5000)
        df["price_usd_log"]     = np.log1p(df["price_usd_clipped"])

        p_grp = sg["price_usd_clipped"]
        df["search_price_mean"] = p_grp.transform("mean")
        df["search_price_min"]  = p_grp.transform("min")
        df["search_price_max"]  = p_grp.transform("max")
        df["search_price_std"]  = p_grp.transform("std").fillna(0)
        df["search_price_cv"]   = df["search_price_std"] / (df["search_price_mean"] + 1e-6)

        df["price_diff_from_mean"] = df["price_usd_clipped"] - df["search_price_mean"]
        df["price_pct_of_mean"]    = df["price_usd_clipped"] / (df["search_price_mean"] + 1e-6)
        df["price_rank_asc"]       = p_grp.rank(method="dense", ascending=True).astype("Int16")
        df["price_rank_desc"]      = p_grp.rank(method="dense", ascending=False).astype("Int16")
        df["is_cheapest_in_search"]       = (df["price_rank_asc"]  == 1).astype("int8")
        df["is_most_expensive_in_search"] = (df["price_rank_desc"] == 1).astype("int8")
        # Percentile rank + z-score were tested and removed — they correlated
        # ~0.99 with the dense ranks and acted as feature-fraction noise
        # generators, costing ~0.002 val NDCG vs the dense-rank-only baseline.

    # ── Star rating ────────────────────────────────────────────────────────
    if "prop_starrating" in df.columns:
        s_grp = sg["prop_starrating"]
        df["search_star_mean"] = s_grp.transform("mean")
        df["search_star_max"]  = s_grp.transform("max")
        df["search_star_min"]  = s_grp.transform("min")
        df["star_diff_from_mean"] = df["prop_starrating"] - df["search_star_mean"]
        df["star_rank_desc"]      = s_grp.rank(method="dense", ascending=False).astype("Int16")
        df["is_best_rated_in_search"] = (df["star_rank_desc"] == 1).astype("int8")

    # ── Review score ───────────────────────────────────────────────────────
    if "prop_review_score" in df.columns:
        r_grp = sg["prop_review_score"]
        df["search_review_mean"]  = r_grp.transform("mean")
        df["search_review_max"]   = r_grp.transform("max")
        df["review_diff_from_mean"] = df["prop_review_score"] - df["search_review_mean"]
        df["review_rank_desc"]      = r_grp.rank(method="dense", ascending=False).astype("Int16")

    # ── Location scores ────────────────────────────────────────────────────
    for col in ["prop_location_score1", "prop_location_score2"]:
        if col in df.columns:
            l_grp = sg[col]
            df[f"{col}_search_mean"]    = l_grp.transform("mean")
            df[f"{col}_diff_from_mean"] = df[col] - df[f"{col}_search_mean"]
            df[f"{col}_rank_desc"]      = l_grp.rank(method="dense", ascending=False).astype("Int16")

    # NOTE (report): affinity_rank_in_search was considered here but removed.
    # srch_query_affinity_score is null for ~94% of rows (hotel never appeared in
    # internet searches). A rank derived from it would also be ~94% NaN — the raw
    # score column already carries the same information for the 6% where it exists,
    # so the rank adds nothing and increases sparsity without benefit.

    # ── Deal rank within search ────────────────────────────────────────────
    if "price_vs_historical_ratio" in df.columns:
        df["deal_rank_in_search"] = sg["price_vs_historical_ratio"].rank(
            method="dense", ascending=True    # lower ratio = better deal = rank 1
        ).astype("Int16")

    # ── Distance within-search ─────────────────────────────────────────────
    # Hotels physically closer to the search origin/destination may be
    # preferred. Existing log_orig_destination_distance / is_long_haul give
    # absolute distance signal; the within-search ranks add the relative
    # ordering that LambdaMART can use directly.
    #
    # orig_destination_distance has NaN for some rows (visitor location
    # unknown). Rank-of-NaN is NaN, which doesn't fit in pandas nullable
    # Int16 in older versions — keep the rank as float32 so NaN flows
    # through naturally. is_closest_in_search uses a bool comparison
    # (NaN == 1 -> False) so NaN rows are correctly treated as "not
    # closest" rather than crashing the cast.
    if "orig_destination_distance" in df.columns:
        d_grp = sg["orig_destination_distance"]
        df["search_distance_mean"]      = d_grp.transform("mean")
        df["distance_diff_from_mean"]   = df["orig_destination_distance"] - df["search_distance_mean"]
        df["distance_rank_asc"]         = d_grp.rank(method="dense",  ascending=True).astype("float32")
        df["distance_pct_rank"]         = d_grp.rank(method="average", pct=True, ascending=True).astype("float32")
        df["is_closest_in_search"]      = (df["distance_rank_asc"] == 1).fillna(False).astype("int8")

    return df


# ============================================================================
# 3.2  INTERACTION FEATURES
# ============================================================================

def add_interaction_features(df):
    """
    Rationale
    ---------
    value_for_money  (stars / price)
        Users implicitly optimise quality-adjusted price.  A 5-star hotel at
        $500 may feel cheaper than a 2-star at $200.  This captures the ratio.

    price_per_night  (price / length_of_stay)
        The dataset notes that price_usd may be total-stay or per-night
        depending on country convention.  Dividing by nights makes it
        comparable across different stay lengths.

    total_cost_proxy  (price × nights)
        Absolute financial commitment.  A user booking 7 nights cares more
        about total cost than nightly rate.

    star_review_interaction  (stars × review)
        Official star rating and user reviews capture different aspects of
        quality.  Hotels where both agree (high × high) are the clearest
        booking signals; disagreement (high stars, low reviews) signals risk.

    review_location_product  (review × location_score1)
        Captures hotels that are both well-reviewed AND well-located.  Neither
        alone is sufficient; the product captures the combination that drives
        premium bookings.

    is_business_trip  (proxy)
        1 adult, 0 children, no Saturday night, ≤2 nights.  Proxy for a
        business traveller.  Business vs leisure intent strongly influences
        which hotel features drive booking.

    rooms_per_adult
        Measures whether the room count matches the party.  1 room for 4
        adults is very different from 4 rooms for 4 adults.  Mismatch
        between party size and rooms signals a less suitable listing.

    is_new_listing / price_vs_historical_ratio / log_price_vs_historical
        Hotels not sold in the last trading period are an unknown quantity.
        For hotels with history, the deal ratio captures whether the current
        price is above or below the hotel's own average — a direct "deal
        detection" signal.  Log-ratio symmetrises the distribution around 0.
    """
    df = df.copy()

    if "price_usd_clipped" in df.columns and "prop_starrating" in df.columns:
        df["value_for_money"] = df["prop_starrating"] / (
            df["price_usd_clipped"].clip(lower=10) + 1e-6
        )
        df["star_price_interaction"] = df["prop_starrating"] * np.log1p(df["price_usd_clipped"])

    if "price_usd" in df.columns and "srch_length_of_stay" in df.columns:
        # TIP 7: Clip price_per_night numerator consistently with price_usd_clipped
        df["price_per_night"] = df["price_usd"].clip(upper=5000) / df["srch_length_of_stay"].clip(lower=1)

    if "price_usd_clipped" in df.columns and "srch_length_of_stay" in df.columns:
        df["total_cost_proxy"] = df["price_usd_clipped"] * df["srch_length_of_stay"]

    if "prop_starrating" in df.columns and "prop_review_score" in df.columns:
        df["star_review_interaction"] = df["prop_starrating"] * df["prop_review_score"]

    if "prop_review_score" in df.columns and "prop_location_score1" in df.columns:
        df["review_location_product"] = df["prop_review_score"] * df["prop_location_score1"]

    if "srch_adults_count" in df.columns and "srch_children_count" in df.columns:
        df["party_size"]  = (df["srch_adults_count"].fillna(0) + df["srch_children_count"].fillna(0)).astype("int8")
        df["has_children"]= (df["srch_children_count"] > 0).astype("int8")

    if ("srch_adults_count" in df.columns and "srch_children_count" in df.columns
            and "srch_saturday_night_bool" in df.columns and "srch_length_of_stay" in df.columns):
        df["is_business_trip"] = (
            (df["srch_adults_count"]      == 1) &
            (df["srch_children_count"]    == 0) &
            (df["srch_saturday_night_bool"]== 0) &
            (df["srch_length_of_stay"]    <= 2)
        ).astype("int8")

    if "srch_room_count" in df.columns and "srch_adults_count" in df.columns:
        adults = df["srch_adults_count"].clip(lower=1)
        df["rooms_per_adult"] = df["srch_room_count"] / adults

    if "srch_booking_window" in df.columns and "srch_length_of_stay" in df.columns:
        df["booking_window_per_night"] = df["srch_booking_window"] / (
            df["srch_length_of_stay"].clip(lower=1) + 1e-6
        )

    if "prop_location_score1" in df.columns and "price_usd_clipped" in df.columns:
        df["location_price_interaction"] = (
            df["prop_location_score1"] / (df["price_usd_clipped"].clip(lower=10) + 1e-6)
        )

    if "prop_log_historical_price" in df.columns and "price_usd" in df.columns:
        df["is_new_listing"] = (df["prop_log_historical_price"] == 0).astype("int8")
        hist_usd = np.where(df["prop_log_historical_price"] > 0,
                            np.exp(df["prop_log_historical_price"]), np.nan)
        df["price_vs_historical_ratio"] = df["price_usd"] / np.where(hist_usd > 0, hist_usd, np.nan)
        df["log_price_vs_historical"]   = np.log(df["price_vs_historical_ratio"].clip(lower=1e-3))

    return df


# ============================================================================
# 3.2  TARGET ENCODING FOR CATEGORICAL ID COLUMNS
# ============================================================================

def add_target_encoded_features(df, train_df):
    """
    Replace high-cardinality categorical ID columns with their smoothed booking
    rates computed from the training set.

    Why target encoding instead of raw integers
    -------------------------------------------
    site_id, prop_country_id, and visitor_location_country_id are nominal IDs
    with no ordinal meaning.  A tree split like "site_id > 14.5" is arbitrary
    — the numeric magnitude is irrelevant.  LightGBM's built-in categorical
    handler or target encoding are both correct approaches; we use target
    encoding here for consistency with the Laplace-smoothed aggregates already
    in the pipeline.

    Why Laplace smoothing (C=15)
    ----------------------------
    Without smoothing, a site that appeared only twice in train and happened to
    have 1 booking would get an encoded value of 0.5 — wildly inflated.
    Smoothing pulls rare IDs toward the global mean, which is the correct
    Bayesian estimate when evidence is limited.

    Leakage prevention
    ------------------
    Stats are always computed from train_df (the raw, pre-split training set),
    never from the df being transformed.  This is the same pattern used in
    add_historical_aggregates_smoothed().

    NOTE (report): EDA (Section 2.14) showed significant variation in booking
    rate across site_id values.  Target encoding converts that finding directly
    into a numeric feature the model can use monotonically.
    """
    df     = df.copy()
    source = train_df if train_df is not None else df
    C      = 15

    if "booking_bool" not in source.columns:
        return df

    g_book = source["booking_bool"].mean()

    for col in ["site_id", "prop_country_id", "visitor_location_country_id"]:
        if col not in df.columns or col not in source.columns:
            continue
        stats = (
            source.groupby(col)
            .agg(n=("booking_bool", "size"), bookings=("booking_bool", "sum"))
            .reset_index()
        )
        stats[f"{col}_te"] = (stats["bookings"] + C * g_book) / (stats["n"] + C)
        df = df.merge(stats[[col, f"{col}_te"]], on=col, how="left")
        df[f"{col}_te"].fillna(g_book, inplace=True)

    return df


# ============================================================================
# 3.2  SEARCH-CONTEXT FEATURES
# ============================================================================

def add_search_context_features(df):
    """
    Rationale
    ---------
    n_hotels_in_search
        A hotel in a 5-result search has a ~20% baseline share-of-attention;
        in a 40-result search it has ~2.5%.  Including list length lets the
        model account for how competitive the context is.

    search_price_cv  (already added in add_search_relative_features — kept
        here as documentation; not duplicated)

    data_completeness_score
        Fraction of key feature columns that are non-null for a given row.
        Hotels with fully populated profiles tend to be more established
        properties on Expedia, which correlates with booking probability
        independently of any single feature value.
    """
    if "srch_id" not in df.columns:
        return df

    df = df.copy()

    # Number of competing hotels shown in this search
    df["n_hotels_in_search"] = df.groupby("srch_id")["prop_id"].transform("count").astype("Int16")

    # Data completeness: fraction of these key columns that are non-null
    completeness_cols = [
        "prop_review_score", "prop_location_score2",
        "srch_query_affinity_score", "orig_destination_distance",
        "visitor_hist_starrating", "visitor_hist_adr_usd",
    ]
    present = [c for c in completeness_cols if c in df.columns]
    if present:
        df["data_completeness_score"] = (
            df[present].notna().sum(axis=1) / len(present)
        ).astype("float32")

    return df


# ============================================================================
# 3.2  COMPETITOR AGGREGATES
# ============================================================================

def add_competitor_aggregates(df):
    """
    Collapse 8 sparse competitor columns into dense aggregate features.

    Rationale
    ---------
    n_comp_expedia_cheaper / n_comp_expedia_more_expensive
        Rather than 24 mostly-missing columns, these counts summarise
        Expedia's competitive position directly.  Per the data dictionary,
        +1 means Expedia has a lower price, 0 means same price, and -1 means
        Expedia has a higher price than the competitor.  A hotel where Expedia
        is cheaper than competitors is a clear booking signal.

    mean_comp_rate_pct_diff
        Average percentage price difference where available.  Gives magnitude
        not just direction of the competitive advantage.
    """
    df = df.copy()

    comp_rate_cols    = [f"comp{i}_rate"              for i in range(1, 9) if f"comp{i}_rate"              in df.columns]
    comp_inv_cols     = [f"comp{i}_inv"               for i in range(1, 9) if f"comp{i}_inv"               in df.columns]
    comp_rate_pct_cols= [f"comp{i}_rate_percent_diff" for i in range(1, 9) if f"comp{i}_rate_percent_diff" in df.columns]

    if comp_rate_cols:
        df["n_comp_available"]              = df[comp_rate_cols].notna().sum(axis=1).astype("int8")
        df["has_comp_info"]                 = (df["n_comp_available"] > 0).astype("int8")
        df["n_comp_expedia_cheaper"]        = sum((df[c] ==  1).astype(int) for c in comp_rate_cols).astype("int8")
        df["n_comp_same_price"]             = sum((df[c] ==  0).astype(int) for c in comp_rate_cols).astype("int8")
        df["n_comp_expedia_more_expensive"] = sum((df[c] == -1).astype(int) for c in comp_rate_cols).astype("int8")
        df["mean_comp_rate"]                = df[comp_rate_cols].mean(axis=1)
        df["is_cheaper_than_any_comp"]      = (df["n_comp_expedia_cheaper"] > 0).astype("int8")
        df["is_more_expensive_than_any_comp"] = (df["n_comp_expedia_more_expensive"] > 0).astype("int8")
        df["is_not_more_expensive_than_any_comp"] = (
            (df["n_comp_expedia_more_expensive"] == 0) &
            (df["n_comp_available"] > 0)
        ).astype("int8")

    if comp_inv_cols:
        df["n_comp_inventory_available"] = df[comp_inv_cols].sum(axis=1).astype("int8")
        df["has_comp_inventory"]         = (df["n_comp_inventory_available"] > 0).astype("int8")

    if comp_rate_pct_cols:
        df["mean_comp_rate_pct_diff"] = df[comp_rate_pct_cols].mean(axis=1)

    return df


# ============================================================================
# 3.2  MISSING VALUE INDICATORS & IMPUTATION  (LEAK-FREE)
# ============================================================================

# Columns imputed with a fixed sentinel (-1) — no train statistics needed
# TIP 3: visitor_hist columns removed from sentinel fill.
# LightGBM handles NaN natively by learning best branch direction.
# has_{col} flags already capture missingness.
_SENTINEL_FILL = {}

# Columns imputed with a train-derived statistic
_STAT_FILL_COLS = [
    "prop_review_score",        # median  (0.5-increment scale)
    "prop_location_score2",     # median
    "orig_destination_distance",# median
    "srch_query_affinity_score",# 5th-percentile  (log-prob; use low value not extreme min)
]


def fit_imputation_stats(train_df):
    """
    Compute all imputation fill values from the training set ONLY.
    Returns a dict that is then passed to add_missing_indicators_and_impute()
    for both train and test, preventing leakage.

    srch_query_affinity_score uses the 5th percentile rather than the minimum
    so that a single extreme outlier in train does not set an unreasonably
    negative fill value for the whole dataset.
    """
    stats = {}
    for col in _STAT_FILL_COLS:
        if col not in train_df.columns:
            continue
        if col == "srch_query_affinity_score":
            stats[col] = float(train_df[col].quantile(0.05))
        else:
            stats[col] = float(train_df[col].median())
    return stats


def add_missing_indicators_and_impute(df, imputation_stats=None):
    """
    Create binary flags for missing values, then impute with sensible defaults.
    Uses pre-calculated imputation_stats to prevent data leakage into the test set!
    """
    df = df.copy()
    
    missing_cols = [
        "prop_review_score",
        "prop_location_score2",
        "srch_query_affinity_score",
        "visitor_hist_starrating",
        "visitor_hist_adr_usd",
        "orig_destination_distance",
    ]
    
    for col in missing_cols:
        if col in df.columns:
            # 1. Create binary flag for missingness
            df[f"has_{col}"] = df[col].notna().astype("int8")
            
            # 2. Impute with sensible defaults
            # TIP 3: Skip visitor_hist columns — leave as NaN for LightGBM
            if col in ("visitor_hist_starrating", "visitor_hist_adr_usd"):
                pass  # Leave as NaN; has_{col} flag captures missingness
                
            elif col == "prop_review_score":
                fill_val = imputation_stats[col] if imputation_stats else df[col].median()
                df[col].fillna(fill_val, inplace=True)
                
            elif col == "prop_location_score2":
                fill_val = imputation_stats[col] if imputation_stats else df[col].median()
                df[col].fillna(fill_val, inplace=True)
                
            elif col == "srch_query_affinity_score":
                fill_val = imputation_stats[col] if imputation_stats else df[col].min()
                df[col].fillna(fill_val, inplace=True)
                
            elif col == "orig_destination_distance":
                fill_val = imputation_stats[col] if imputation_stats else df[col].median()
                df[col].fillna(fill_val, inplace=True)
    
    # Create aggregate "is_new_user" flag
    if "has_visitor_hist_starrating" in df.columns and "has_visitor_hist_adr_usd" in df.columns:
        df["is_new_user"] = (
            (df["has_visitor_hist_starrating"] == 0) & 
            (df["has_visitor_hist_adr_usd"] == 0)
        ).astype("int8")
    
    return df


# ============================================================================
# 3.2  VISITOR HISTORY FEATURES
# ============================================================================

def add_visitor_history_features(df):
    """
    Create features comparing hotel offers to the visitor's historical preferences.
    Missing histories are left as NaN so LightGBM can branch them separately 
    from 'perfect match' (0 diff) users.
    """
    df = df.copy()

    if "prop_starrating" in df.columns and "visitor_hist_starrating" in df.columns:
        df["star_diff_vs_history"] = df["prop_starrating"] - df["visitor_hist_starrating"]
        # TIP 8: Use NaN directly for ratios; let LightGBM handle it
        # replace(0, np.nan) treats zero history same as missing
        df["star_vs_history_ratio"] = df["prop_starrating"] / df["visitor_hist_starrating"].replace(0, np.nan)

    if "price_usd" in df.columns and "visitor_hist_adr_usd" in df.columns:
        df["price_diff_vs_history"] = df["price_usd"] - df["visitor_hist_adr_usd"]
        # TIP 8: Use NaN directly for ratios; let LightGBM handle it
        df["price_vs_history_ratio"] = df["price_usd"] / df["visitor_hist_adr_usd"].replace(0, np.nan)

    return df

# ============================================================================
# 3.1  POSITION BIAS  (train only — position not in test)
# ============================================================================

_POSITION_COLS = [
    "position_bucket",
    "position_inverse_propensity",
    "position_log_inverse_propensity",
]


def add_position_bias_features(df, train_df=None):
    """
    Rationale
    ---------
    Expedia's display position strongly influences whether a user clicks (a
    hotel shown at position 1 gets far more clicks than position 10 purely
    because of visibility).  This contaminates click_bool as a relevance
    signal.

    position_inverse_propensity  = 1 / P(click | position)
        Up-weights observations where click probability was low due to low
        position.  Can be used as a sample weight during LambdaMART training
        to partially debias the training signal.

    position_bucket  (ordinal 0–6)
        Bucketed version for use as a categorical feature in train.  At
        prediction time (test), these are filled with NaN — the model learns
        to fall back on its other features.

    IMPORTANT: 'position' is not in the test set.  This function returns df
    unchanged when position is absent.  build_phase3_features() then fills
    the resulting column gaps in test with NaN so train and test share the
    same column schema.
    """
    if "position" not in df.columns:
        return df

    df = df.copy()

    df["position_bucket"] = pd.cut(
        df["position"],
        bins=[-1, 0, 2, 5, 10, 20, 40, 500],
        labels=False,
    ).astype("int8")

    if train_df is not None and "click_bool" in train_df.columns:
        pos_ctr = train_df.groupby("position")["click_bool"].agg(["sum", "size"])
        pos_ctr["ctr"] = (pos_ctr["sum"] / pos_ctr["size"]).clip(lower=0.001)
        ctr_dict = pos_ctr["ctr"].to_dict()
        df["position_inverse_propensity"] = df["position"].map(
            lambda x: 1.0 / ctr_dict.get(x, 0.01)
        )
    else:
        df["position_inverse_propensity"] = 1.0 / (df["position"].astype(float) + 1.0)

    df["position_log_inverse_propensity"] = np.log1p(df["position_inverse_propensity"])
    return df


# ============================================================================
# 3.2  HISTORICAL PROPERTY & DESTINATION AGGREGATES
# ============================================================================

def add_historical_aggregates_smoothed(df, train_df=None):
    """
    Rationale
    ---------
    prop_booking_rate_smooth / prop_click_rate_smooth
        A hotel's past booking/click rate is one of the strongest individual
        predictors in LTR tasks.  Laplace smoothing (C=15 pseudo-observations)
        prevents rare properties from getting extreme rates.

    prop_mean_position_when_shown / prop_median_position
        Expedia's own organic ranking is a powerful prior.  These position
        summaries are computed only on non-random rows (random_bool=0) when
        available, so they capture Expedia's normal ranking belief rather than
        randomized experiment positions.

    prop_mean_price / prop_std_price / prop_price_p10 / prop_price_p90
        Historical price distribution for the property.  The model can combine
        these with current price to infer deal strength and price volatility.

    prop_book_rate_given_clicked
        Smoothed conversion rate among clicked rows: once a property gets user
        attention, how often does that attention become a booking?

    prop_count_searches / prop_log_count_searches
        Historical exposure/popularity.  The log-scaled version is usually more
        stable for tree splits because property counts are highly skewed.

    dest_booking_rate_smooth
        Destination-level popularity — some cities consistently drive higher
        bookings regardless of specific hotel.

    Computed on train_df only and merged into both train and test to prevent
    leakage (test rows must not influence the aggregate statistics).
    """
    df = df.copy()
    source = train_df if train_df is not None else df
    C = 15

    if "booking_bool" not in source.columns:
        return df

    g_book  = source["booking_bool"].mean()
    g_click = source["click_bool"].mean()
    g_book_given_click = (
        source.loc[source["click_bool"] == 1, "booking_bool"].mean()
        if source["click_bool"].sum() > 0 else g_book
    )

    if "prop_id" in df.columns:
        prop_stats = source.groupby("prop_id").agg(
            searches=("srch_id",      "size"),
            bookings=("booking_bool", "sum"),
            clicks  =("click_bool",   "sum"),
        ).reset_index()
        prop_stats["prop_booking_rate_smooth"] = (prop_stats["bookings"] + C * g_book)  / (prop_stats["searches"] + C)
        prop_stats["prop_click_rate_smooth"]   = (prop_stats["clicks"]   + C * g_click) / (prop_stats["searches"] + C)
        prop_stats["prop_book_rate_given_clicked"] = (
            (prop_stats["bookings"] + C * g_book_given_click) /
            (prop_stats["clicks"] + C)
        )
        prop_stats["prop_count_searches"] = prop_stats["searches"].astype("int32")
        prop_stats["prop_log_count_searches"] = np.log1p(prop_stats["prop_count_searches"])

        merge_cols = [
            "prop_id",
            "prop_booking_rate_smooth",
            "prop_click_rate_smooth",
            "prop_book_rate_given_clicked",
            "prop_count_searches",
            "prop_log_count_searches",
        ]

        if "price_usd" in source.columns:
            price_stats = source.groupby("prop_id")["price_usd"].agg(
                prop_mean_price="mean",
                prop_std_price="std",
                prop_price_p10=lambda s: s.quantile(0.10),
                prop_price_p90=lambda s: s.quantile(0.90),
            ).reset_index()
            prop_stats = prop_stats.merge(price_stats, on="prop_id", how="left")
            merge_cols.extend(["prop_mean_price", "prop_std_price", "prop_price_p10", "prop_price_p90"])

        if "position" in source.columns:
            pos_source = source
            if "random_bool" in source.columns:
                pos_source = source[source["random_bool"] == 0]
            if not pos_source.empty:
                pos_stats = pos_source.groupby("prop_id")["position"].agg(
                    prop_mean_position_when_shown="mean",
                    prop_median_position="median",
                ).reset_index()
                prop_stats = prop_stats.merge(pos_stats, on="prop_id", how="left")
                merge_cols.extend(["prop_mean_position_when_shown", "prop_median_position"])

        df = df.merge(prop_stats[merge_cols], on="prop_id", how="left")
        df["prop_booking_rate_smooth"] = df["prop_booking_rate_smooth"].fillna(g_book)
        df["prop_click_rate_smooth"] = df["prop_click_rate_smooth"].fillna(g_click)
        df["prop_book_rate_given_clicked"] = df["prop_book_rate_given_clicked"].fillna(g_book_given_click)
        df["prop_count_searches"] = df["prop_count_searches"].fillna(0).astype("int32")
        df["prop_log_count_searches"] = df["prop_log_count_searches"].fillna(0.0)

        if "prop_mean_price" in df.columns:
            df["prop_mean_price"] = df["prop_mean_price"].fillna(source["price_usd"].mean())
            df["prop_std_price"] = df["prop_std_price"].fillna(0.0)
            df["prop_price_p10"] = df["prop_price_p10"].fillna(source["price_usd"].quantile(0.10))
            df["prop_price_p90"] = df["prop_price_p90"].fillna(source["price_usd"].quantile(0.90))

        if "prop_mean_position_when_shown" in df.columns:
            pos_fill_source = source
            if "random_bool" in source.columns:
                pos_fill_source = source[source["random_bool"] == 0]
            if pos_fill_source.empty:
                pos_fill_source = source
            df["prop_mean_position_when_shown"] = df["prop_mean_position_when_shown"].fillna(
                pos_fill_source["position"].mean()
            )
            df["prop_median_position"] = df["prop_median_position"].fillna(
                pos_fill_source["position"].median()
            )

    if "srch_destination_id" in df.columns:
        dest_stats = source.groupby("srch_destination_id").agg(
            searches=("srch_id",      "size"),
            bookings=("booking_bool", "sum"),
        ).reset_index()
        dest_stats["dest_booking_rate_smooth"] = (dest_stats["bookings"] + C * g_book) / (dest_stats["searches"] + C)
        df = df.merge(dest_stats[["srch_destination_id", "dest_booking_rate_smooth"]],
                      on="srch_destination_id", how="left")
        df["dest_booking_rate_smooth"].fillna(g_book, inplace=True)

    # ── Unbiased prop priors from random_bool == 1 subset ─────────────────
    # When random_bool == 1 Expedia displayed hotels in random order, so
    # clicks and bookings on those rows are *not* contaminated by position
    # bias — a hotel at position 30 in a randomised search was just as
    # likely to be examined as one at position 1. Booking and click rates
    # computed only on this subset are the closest thing to an unbiased
    # "intrinsic attractiveness" signal for each property.
    #
    # Reference: Wang et al. 2018 (KDD) "Position Bias Estimation for
    # Unbiased Learning to Rank" specifically recommends using randomised
    # display data for unbiased relevance estimates.
    #
    # We use stronger smoothing (C_rb = 25) because the random_bool==1
    # subset is only ~30% of training rows, so per-prop sample sizes are
    # smaller and noisier than the full-data prop_booking_rate_smooth.
    if "random_bool" in source.columns and "prop_id" in df.columns:
        rb_source = source[source["random_bool"] == 1]
        if len(rb_source) > 0:
            C_rb = 25
            g_book_rb  = float(rb_source["booking_bool"].mean())
            g_click_rb = float(rb_source["click_bool"].mean())

            rb_stats = rb_source.groupby("prop_id").agg(
                rb_searches=("srch_id",      "size"),
                rb_bookings=("booking_bool", "sum"),
                rb_clicks  =("click_bool",   "sum"),
            ).reset_index()
            rb_stats["prop_unbiased_book_rate"] = (
                (rb_stats["rb_bookings"] + C_rb * g_book_rb) /
                (rb_stats["rb_searches"] + C_rb)
            )
            rb_stats["prop_unbiased_click_rate"] = (
                (rb_stats["rb_clicks"] + C_rb * g_click_rb) /
                (rb_stats["rb_searches"] + C_rb)
            )
            rb_stats["prop_unbiased_log_count"] = np.log1p(rb_stats["rb_searches"])

            df = df.merge(
                rb_stats[[
                    "prop_id",
                    "prop_unbiased_book_rate",
                    "prop_unbiased_click_rate",
                    "prop_unbiased_log_count",
                ]],
                on="prop_id",
                how="left",
            )
            df["prop_unbiased_book_rate"]  = df["prop_unbiased_book_rate"].fillna(g_book_rb)
            df["prop_unbiased_click_rate"] = df["prop_unbiased_click_rate"].fillna(g_click_rb)
            df["prop_unbiased_log_count"]  = df["prop_unbiased_log_count"].fillna(0.0)

    # ── Property × destination smoothed prior (DISABLED — see report note) ──
    # Tested with C_pair=50 and val NDCG dropped 0.027. The (dest, prop) cells
    # are too sparse: a train row often dominates its own pair's smoothed mean,
    # which doesn't transfer to val (where rows aren't in the aggregate).
    # Standard fix is out-of-fold target encoding (Micci-Barreca 2001) — left
    # as future work; the prop-only and dest-only smoothed rates already
    # capture most of this signal.
    # if {"srch_destination_id", "prop_id"}.issubset(df.columns) and \
    #    {"srch_destination_id", "prop_id"}.issubset(source.columns):
    #     ... (block removed for now)

    return df


# ============================================================================
# 3.9  MAIN FEATURE ENGINEERING PIPELINE
# ============================================================================

def build_phase3_features(train_df, test_df=None):
    """
    Apply all Phase 3 feature engineering steps in sequence.

    CRITICAL design rules
    ---------------------
    1. Aggregates (smoothed rates, imputation stats) are ALWAYS computed on
       train_df and then applied to both train and test.
    2. add_missing_indicators_and_impute() receives pre-fitted stats so test
       rows cannot influence fill values (leakage fix).
    3. Position-derived columns are NaN-filled in test so FEATURE_COLS built
       from train is compatible with test at prediction time (crash fix).
    """
    print("\n" + "=" * 72)
    print("PHASE 3: FEATURE ENGINEERING & DATA PREPARATION")
    print("=" * 72)

    train = train_df.copy()
    test  = test_df.copy() if test_df is not None else None

    # ── Target variable (train only) ─────────────────────────────────────
    if "click_bool" in train.columns:
        train["relevance"] = construct_relevance_target(train)
        rel_counts = train["relevance"].value_counts().sort_index()
        print("\n--- Target variable ---")
        for grade, cnt in rel_counts.items():
            label = {0: "ignored", 1: "clicked", 5: "booked"}.get(grade, str(grade))
            print(f"  Grade {grade} ({label:<8s}): {cnt:>10,}  ({cnt/len(train)*100:>5.2f}%)")

    # ── Fit imputation stats on train BEFORE any transformation ──────────
    imputation_stats = fit_imputation_stats(train_df)

    # ── Steps applied identically to train and test ───────────────────────
    print("\n--- Adding feature groups ---")

    stateless_steps = [
        ("Date features",             add_date_features),
        ("Market & country features", add_market_features),
        ("Within-search relatives",   add_search_relative_features),
        ("Interaction features",      add_interaction_features),   # must run before search_relative (deal_rank needs ratio)
        ("Search context features",   add_search_context_features),
        ("Visitor history features",  add_visitor_history_features),
        ("Competitor aggregates",     add_competitor_aggregates),
    ]

    for step_name, step_func in stateless_steps:
        train = step_func(train)
        if test is not None:
            test = step_func(test)
        print(f"  ✓ {step_name}")

    # ── Imputation: use train-fitted stats for both ───────────────────────
    train = add_missing_indicators_and_impute(train, imputation_stats)
    if test is not None:
        test = add_missing_indicators_and_impute(test, imputation_stats)
    print("  ✓ Missing indicators & imputation (leak-free)")

    # ── Position bias (train only — position absent from test) ────────────
    train = add_position_bias_features(train, train_df=train_df)
    if test is not None:
        test = add_position_bias_features(test, train_df=train_df)
        # Fill columns that only exist in train (position was not in test)
        for col in _POSITION_COLS:
            if col in train.columns and col not in test.columns:
                test[col] = np.nan
    print("  ✓ Position bias features (NaN-filled in test)")

    # ── Historical aggregates (compute on train, apply to both) ──────────
    train = add_historical_aggregates_smoothed(train, train_df=train_df)
    if test is not None:
        test = add_historical_aggregates_smoothed(test, train_df=train_df)
    print("  ✓ Historical aggregates (property & destination)")

    # ── Target-encode categorical ID columns (compute on train) ───────────
    # Gap B fix: site_id / prop_country_id / visitor_location_country_id are
    # nominal IDs; raw integers have no ordinal meaning for tree splits.
    # The _te columns replace them as model features; the raw ID columns are
    # kept in the dataframe but must be excluded from FEATURE_COLS (see notebook
    # EXCLUDE_COLS). See add_target_encoded_features() for full rationale.
    train = add_target_encoded_features(train, train_df=train_df)
    if test is not None:
        test = add_target_encoded_features(test, train_df=train_df)
    print("  ✓ Target-encoded categoricals (site_id, prop_country_id, visitor_country)")

    # ── Memory optimisation ───────────────────────────────────────────────
    print("\n--- Optimising memory ---")
    train = reduce_mem_usage(train)
    if test is not None:
        test = reduce_mem_usage(test)

    # ── Summary ───────────────────────────────────────────────────────────
    n_new = len(train.columns) - len(train_df.columns)
    print(f"\n--- Summary ---")
    print(f"  Train: {train.shape[0]:>10,} rows × {train.shape[1]:>3} cols  (+{n_new} new)")
    if test is not None:
        missing_in_test = set(train.columns) - set(test.columns)
        print(f"  Test:  {test.shape[0]:>10,} rows × {test.shape[1]:>3} cols")
        if missing_in_test:
            print(f"  WARNING: columns in train but not test: {missing_in_test}")

    stats = {
        "train_shape":      train.shape,
        "test_shape":       test.shape if test is not None else None,
        "n_new_features":   n_new,
        "feature_cols":     train.columns.tolist(),
        "imputation_stats": imputation_stats,
    }
    return train, test, stats


# ============================================================================
# 3.3  TRAIN / VALIDATION SPLIT
# ============================================================================

def train_val_split(df, split_ratio=0.8, split_by="temporal"):
    """
    Temporal split for already-engineered data.

    Prefer temporal_split_raw() before build_phase3_features() for local
    validation. Splitting already-engineered data is kept only for legacy
    experiments where aggregate leakage is not a concern.
    """
    print("\n" + "=" * 72)
    print("TRAIN/VALIDATION SPLIT")
    print("=" * 72)

    if split_by == "temporal" and "search_date" in df.columns:
        df = df.copy()
        df["search_date_ordinal"] = df["search_date"].apply(
            lambda x: x.toordinal() if pd.notna(x) else np.nan
        )
        cutoff = int(np.nanpercentile(df["search_date_ordinal"], split_ratio * 100))
        cutoff_date = pd.Timestamp.fromordinal(cutoff).date()

        train_split = df[df["search_date"] <= cutoff_date].reset_index(drop=True)
        val_split   = df[df["search_date"] >  cutoff_date].reset_index(drop=True)

        print(f"  Strategy : TEMPORAL  (cutoff {cutoff_date})")
        print(f"  Train    : {len(train_split):>10,} rows  ({len(train_split)/len(df)*100:.1f}%)")
        print(f"  Val      : {len(val_split):>10,} rows  ({len(val_split)/len(df)*100:.1f}%)")

    elif split_by == "random":
        rng = np.random.default_rng(42)
        idx = rng.permutation(len(df))
        n   = int(len(df) * split_ratio)
        train_split = df.iloc[idx[:n]].reset_index(drop=True)
        val_split   = df.iloc[idx[n:]].reset_index(drop=True)
        print(f"  Strategy : RANDOM")
        print(f"  Train    : {len(train_split):>10,} rows  ({len(train_split)/len(df)*100:.1f}%)")
        print(f"  Val      : {len(val_split):>10,} rows  ({len(val_split)/len(df)*100:.1f}%)")
    else:
        raise ValueError(f"split_by={split_by!r} but search_date missing={('search_date' not in df.columns)}")

    # LightGBM LambdaMART requires rows sorted by group
    train_split = train_split.sort_values("srch_id").reset_index(drop=True)
    val_split   = val_split.sort_values("srch_id").reset_index(drop=True)
    print("  ✓ Rows sorted by srch_id (required for LambdaMART group array)")

    return train_split, val_split


def temporal_split_raw(df, split_ratio=0.8):
    """
    Split raw training rows chronologically before feature engineering.

    This is the leakage-free setup for local validation: target encodings,
    historical booking/click rates, imputation stats, and position propensities
    must be fitted only on train_raw_split and then applied to val_raw_split.
    """
    if "date_time" not in df.columns:
        raise ValueError("temporal_split_raw requires a date_time column")

    raw = df.copy()
    dt = pd.to_datetime(raw["date_time"], errors="coerce")
    cutoff = dt.quantile(split_ratio)

    train_raw_split = raw[dt <= cutoff].copy()
    val_raw_split = raw[dt > cutoff].copy()

    print("\n" + "=" * 72)
    print("RAW TEMPORAL TRAIN/VALIDATION SPLIT")
    print("=" * 72)
    print(f"  Cutoff   : {cutoff}")
    print(f"  Train raw: {len(train_raw_split):>10,} rows  ({len(train_raw_split)/len(raw)*100:.1f}%)")
    print(f"  Val raw  : {len(val_raw_split):>10,} rows  ({len(val_raw_split)/len(raw)*100:.1f}%)")

    return train_raw_split.reset_index(drop=True), val_raw_split.reset_index(drop=True)


if __name__ == "__main__":
    print("Loading data...")
    train = pd.read_csv("datasets/training_set_VU_DM.csv")
    test  = pd.read_csv("datasets/test_set_VU_DM.csv")
    print(f"Train: {train.shape}  Test: {test.shape}")

    train_raw_split, val_raw_split = temporal_split_raw(train, split_ratio=0.8)
    train_split, val_split, stats = build_phase3_features(train_raw_split, val_raw_split)
    if "relevance" not in val_split.columns and {"click_bool", "booking_bool"}.issubset(val_split.columns):
        val_split["relevance"] = construct_relevance_target(val_split)

    train_fe_full, test_fe, final_stats = build_phase3_features(train, test)
    print("\n✅ Phase 3 complete.")
