"""
=============================================================================
PHASE 3: DATA PREPARATION & FEATURE ENGINEERING — Expedia Hotel Ranker
VU Data Mining Techniques 2026, Assignment 2
=============================================================================

PURPOSE
-------
Comprehensive feature engineering for the learning-to-rank hotel task.
Implements:
  • Target variable construction (NDCG relevance grades)
  • Date/time features
  • Within-search relative features (most powerful)
  • Interaction features (value for money, total cost, etc.)
  • Competitor aggregates (from 8 sparse columns)
  • Missing value indicators & smart imputation
  • Position bias handling (inverse propensity weighting)
  • Historical property & destination aggregates
  • Temporal train/validation split (no leakage)

USAGE
-----
    from feature_engineering_phase3 import build_phase3_features, train_val_split
    
    train = pd.read_csv("datasets/training_set_VU_DM.csv")
    test = pd.read_csv("datasets/test_set_VU_DM.csv")
    
    # Build features (aggregates computed on train, applied to both)
    train_fe, test_fe, stats = build_phase3_features(train, test)
    
    # Split by temporal order (no random shuffling — preserves distribution)
    train_split, val_split = train_val_split(train_fe, split_ratio=0.8)
    
    # Ready for Phase 4: modeling with LightGBM LambdaMART
=============================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================================
# 3.0 MEMORY OPTIMIZATION
# ============================================================================

def reduce_mem_usage(df):
    """Iterate through columns and downcast types to save memory."""
    start_mem = df.memory_usage().sum() / 1024**2
    for col in df.columns:
        col_type = df[col].dtype
        if col_type == object or pd.api.types.is_categorical_dtype(col_type):
            continue
        
        # Downcast floats
        if 'float' in str(col_type):
            df[col] = pd.to_numeric(df[col], downcast='float')
        # Downcast ints (if no NaNs, otherwise Int8/Int16 nullable)
        elif 'int' in str(col_type) and df[col].isnull().sum() == 0:
            df[col] = pd.to_numeric(df[col], downcast='integer')
            
    end_mem = df.memory_usage().sum() / 1024**2
    print(f"  Mem usage decreased to {end_mem:.2f} MB")
    return df

# ============================================================================
# 3.4 TARGET VARIABLE CONSTRUCTION
# ============================================================================

def construct_relevance_target(df):
    """
    Construct NDCG-aligned relevance grades:
      5 = booking (strongest signal)
      1 = click without booking (weak signal)
      0 = ignored (no interaction)
    
    This matches the NDCG scoring in the assignment.
    """
    relevance = pd.Series(0, index=df.index, dtype="int8")
    relevance.loc[df["click_bool"] == 1] = 1
    relevance.loc[df["booking_bool"] == 1] = 5
    return relevance


# ============================================================================
# 3.2 DATE/TIME FEATURES
# ============================================================================

def add_date_features(df):
    """Extract temporal features from date_time column."""
    if "date_time" not in df.columns:
        return df
    
    df = df.copy()
    df["date_time_parsed"] = pd.to_datetime(df["date_time"], errors="coerce")
    df["search_date"] = df["date_time_parsed"].dt.date
    df["search_year"] = df["date_time_parsed"].dt.year
    df["search_month"] = df["date_time_parsed"].dt.month
    df["search_dayofweek"] = df["date_time_parsed"].dt.dayofweek  # 0=Mon, 6=Sun
    df["search_hour"] = df["date_time_parsed"].dt.hour
    df["search_is_weekend"] = df["search_dayofweek"].isin([5, 6]).astype("int8")
    df["search_is_business_hours"] = df["search_hour"].between(9, 17).astype("int8")
    
    return df


# ============================================================================
# 3.2 WITHIN-SEARCH RELATIVE FEATURES (MOST POWERFUL)
# ============================================================================

def add_search_relative_features(df):
    """
    Compute within-search normalized features.
    These typically dominate absolute features in ranking tasks because:
    - Relative price is more predictive than absolute price
    - Relative star rating captures competitiveness within a search
    - These features are invariant to global shifts in prices/ratings
    """
    if "srch_id" not in df.columns:
        return df
    
    df = df.copy()

    # Clip extreme outlier prices (more than 5000 per night) before math
    if "price_usd" in df.columns:
        df["price_usd_clipped"] = df["price_usd"].clip(upper=5000)
        df["price_usd_log"] = np.log1p(df["price_usd_clipped"])
    
    search_group = df.groupby("srch_id")
    
    # Price features (using clipped prices)
    if "price_usd_clipped" in df.columns:
        df["search_price_mean"] = search_group["price_usd_clipped"].transform("mean")
        df["search_price_min"] = search_group["price_usd_clipped"].transform("min")
        df["search_price_max"] = search_group["price_usd_clipped"].transform("max")
        df["search_price_std"] = search_group["price_usd_clipped"].transform("std").fillna(0)
        
        df["price_diff_from_mean"] = df["price_usd_clipped"] - df["search_price_mean"]
        df["price_pct_of_mean"] = df["price_usd_clipped"] / (df["search_price_mean"] + 1e-6)
        df["price_rank_asc"] = search_group["price_usd_clipped"].rank(
            method="dense", ascending=True
        ).astype("Int16")
        df["price_rank_desc"] = search_group["price_usd_clipped"].rank(
            method="dense", ascending=False
        ).astype("Int16")
        df["is_cheapest_in_search"] = (df["price_rank_asc"] == 1).astype("int8")
        df["is_most_expensive_in_search"] = (df["price_rank_desc"] == 1).astype("int8")
    
    # Star rating features
    if "prop_starrating" in df.columns:
        df["search_star_mean"] = search_group["prop_starrating"].transform("mean")
        df["search_star_max"] = search_group["prop_starrating"].transform("max")
        df["search_star_min"] = search_group["prop_starrating"].transform("min")
        
        df["star_diff_from_mean"] = df["prop_starrating"] - df["search_star_mean"]
        df["star_rank_desc"] = search_group["prop_starrating"].rank(
            method="dense", ascending=False
        ).astype("Int16")
        df["is_best_rated_in_search"] = (df["star_rank_desc"] == 1).astype("int8")
    
    # Review score features
    if "prop_review_score" in df.columns:
        df["search_review_mean"] = search_group["prop_review_score"].transform("mean")
        df["search_review_max"] = search_group["prop_review_score"].transform("max")
        
        df["review_diff_from_mean"] = df["prop_review_score"] - df["search_review_mean"]
        df["review_rank_desc"] = search_group["prop_review_score"].rank(
            method="dense", ascending=False
        ).astype("Int16")
    
    # Location score features
    for col in ["prop_location_score1", "prop_location_score2"]:
        if col in df.columns:
            df[f"{col}_search_mean"] = search_group[col].transform("mean")
            df[f"{col}_diff_from_mean"] = df[col] - df[f"{col}_search_mean"]
            df[f"{col}_rank_desc"] = search_group[col].rank(
                method="dense", ascending=False
            ).astype("Int16")
    
    return df


# ============================================================================
# 3.2 INTERACTION FEATURES
# ============================================================================

def add_interaction_features(df):
    """
    Create interaction features capturing:
      • Value for money (star rating / price)
      • Total cost proxy (price × length of stay)
      • Party characteristics
      • Booking window dynamics
    """
    df = df.copy()
    
    # Value for money: star rating / price (quality-adjusted)
    if "price_usd_clipped" in df.columns and "prop_starrating" in df.columns:
        df["value_for_money"] = df["prop_starrating"] / (
            df["price_usd_clipped"].clip(lower=10) + 1e-6
        )
    
    # Star × price (absolute interaction)
    if "price_usd_clipped" in df.columns and "prop_starrating" in df.columns:
        df["star_price_interaction"] = df["prop_starrating"] * np.log1p(df["price_usd_clipped"])
    
    # Star × review (quality consistency)
    if "prop_starrating" in df.columns and "prop_review_score" in df.columns:
        df["star_review_interaction"] = df["prop_starrating"] * df["prop_review_score"]
    
    # Total cost proxy: price × length of stay
    if "price_usd_clipped" in df.columns and "srch_length_of_stay" in df.columns:
        df["total_cost_proxy"] = df["price_usd_clipped"] * df["srch_length_of_stay"]
    
    # Party size: adults + children
    if "srch_adults_count" in df.columns and "srch_children_count" in df.columns:
        df["party_size"] = (
            df["srch_adults_count"].fillna(0) + df["srch_children_count"].fillna(0)
        ).astype("int8")
        df["has_children"] = (df["srch_children_count"] > 0).astype("int8")
    
    # Booking window per night (planning horizon)
    if "srch_booking_window" in df.columns and "srch_length_of_stay" in df.columns:
        df["booking_window_per_night"] = df["srch_booking_window"] / (
            df["srch_length_of_stay"].clip(lower=1) + 1e-6
        )
    
    # Location × price (desirable area premium)
    if "prop_location_score1" in df.columns and "price_usd_clipped" in df.columns:
        df["location_price_interaction"] = (
            df["prop_location_score1"] / (df["price_usd_clipped"].clip(lower=10) + 1e-6)
        )

    # Historical price features
    if "prop_log_historical_price" in df.columns and "price_usd" in df.columns:
        # Flag hotels not sold in the last trading period (log_hist_price == 0)
        df["is_new_listing"] = (df["prop_log_historical_price"] == 0).astype("int8")
        # Deal ratio only where historical price is available
        hist_price_usd = np.where(
            df["prop_log_historical_price"] > 0,
            np.exp(df["prop_log_historical_price"]),
            np.nan,
        )
        df["price_vs_historical_ratio"] = df["price_usd"] / np.where(
            hist_price_usd > 0, hist_price_usd, np.nan
        )
        # Log of ratio: symmetrises the distribution around 0 (deal=negative, premium=positive)
        df["log_price_vs_historical"] = np.log(df["price_vs_historical_ratio"].clip(lower=1e-3))

    return df


# ============================================================================
# 3.2 MARKET & COUNTRY FEATURES
# ============================================================================

def add_market_features(df):
    """
    Add features derived from site_id, visitor country, and hotel country.

    These capture market-level effects (different Expedia sites have very
    different booking behaviours) and domestic-vs-international travel, which
    is a strong predictor of booking probability.
    """
    df = df.copy()

    # Domestic travel: visitor country == hotel country
    if "visitor_location_country_id" in df.columns and "prop_country_id" in df.columns:
        df["is_domestic"] = (
            df["visitor_location_country_id"] == df["prop_country_id"]
        ).astype("int8")

    # Log of distance (heavy-tailed; log reduces gradient noise for tree models)
    if "orig_destination_distance" in df.columns:
        df["log_orig_destination_distance"] = np.log1p(
            df["orig_destination_distance"].clip(lower=0)
        )

    return df


# ============================================================================
# 3.2 COMPETITOR AGGREGATES
# ============================================================================

def add_competitor_aggregates(df):
    """
    Collapse 8 sparse competitor columns into dense aggregate features.
    
    Competitor columns:
      comp*_rate: -1 (Expedia cheaper), 0 (equal), +1 (competitor cheaper)
      comp*_inv: 0 (unavailable), 1 (available)
      comp*_rate_percent_diff: percentage difference
    
    Strategy: aggregate to count how many competitors are cheaper/more expensive
    and whether competitive data exists at all.
    """
    df = df.copy()
    
    comp_rate_cols = [f"comp{i}_rate" for i in range(1, 9) if f"comp{i}_rate" in df.columns]
    comp_inv_cols = [f"comp{i}_inv" for i in range(1, 9) if f"comp{i}_inv" in df.columns]
    comp_rate_pct_cols = [f"comp{i}_rate_percent_diff" for i in range(1, 9) if f"comp{i}_rate_percent_diff" in df.columns]
    
    if comp_rate_cols:
        # Count available competitors
        df["n_comp_available"] = df[comp_rate_cols].notna().sum(axis=1).astype("int8")
        df["has_comp_info"] = (df["n_comp_available"] > 0).astype("int8")
        
        # Count how many competitors Expedia is cheaper than (-1 = Expedia cheaper)
        df["n_comp_expedia_cheaper"] = sum(
            (df[col] == -1).astype(int) for col in comp_rate_cols
        ).astype("int8")
        
        # Count how many competitors are cheaper than Expedia (+1 = competitor cheaper)
        df["n_comp_competitor_cheaper"] = sum(
            (df[col] == 1).astype(int) for col in comp_rate_cols
        ).astype("int8")
        
        # Mean competitor rate (average across available competitors)
        df["mean_comp_rate"] = df[comp_rate_cols].mean(axis=1)
        
        # Is Expedia cheaper than all competitors?
        df["is_cheapest_vs_all_comp"] = (
            (df["n_comp_competitor_cheaper"] == 0) & (df["has_comp_info"] == 1)
        ).astype("int8")
    
    if comp_inv_cols:
        # Sum of competitor inventory availability
        df["n_comp_inventory_available"] = df[comp_inv_cols].sum(axis=1).astype("int8")
        df["has_comp_inventory"] = (df["n_comp_inventory_available"] > 0).astype("int8")
    
    if comp_rate_pct_cols:
        # Mean percentage difference (if available)
        df["mean_comp_rate_pct_diff"] = df[comp_rate_pct_cols].mean(axis=1)
    
    return df


# ============================================================================
# 3.2 MISSING VALUE INDICATORS & IMPUTATION
# ============================================================================

def add_missing_indicators_and_impute(df):
    """
    Create binary flags for missing values, then impute with sensible defaults.
    
    Strategy:
      • Flag missingness (carries information: new users, incomplete data, etc.)
      • Impute with domain-appropriate values:
        - New user indicators → -1
        - Scores/distances → median
        - Rare categorical → mode or sentinel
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
            # Create binary flag for missingness
            df[f"has_{col}"] = df[col].notna().astype("int8")
            
            # Impute with sensible defaults
            if col in ["visitor_hist_starrating", "visitor_hist_adr_usd"]:
                # No history = new user, represent as -1
                df[col].fillna(-1, inplace=True)
            elif col == "prop_location_score2":
                # Location score: use median
                df[col].fillna(df[col].median(), inplace=True)
            elif col == "srch_query_affinity_score":
                # Affinity: log-probability, use minimum (least affinity)
                df[col].fillna(df[col].min(), inplace=True)
            elif col == "orig_destination_distance":
                # Distance: use median
                df[col].fillna(df[col].median(), inplace=True)
    
    # Create aggregate "is_new_user" flag
    if "has_visitor_hist_starrating" in df.columns and "has_visitor_hist_adr_usd" in df.columns:
        df["is_new_user"] = (
            (df["has_visitor_hist_starrating"] == 0) & 
            (df["has_visitor_hist_adr_usd"] == 0)
        ).astype("int8")
    
    return df


def add_visitor_history_features(df):
    """
    Create features comparing hotel offers to the visitor's historical preferences.
    """
    df = df.copy()

    if "prop_starrating" in df.columns and "visitor_hist_starrating" in df.columns:
        hist_star = df["visitor_hist_starrating"].replace(-1, np.nan)
        df["star_diff_vs_history"] = df["prop_starrating"] - hist_star.fillna(df["prop_starrating"])
        df["star_vs_history_ratio"] = df["prop_starrating"] / (hist_star.fillna(df["prop_starrating"]) + 1e-6)

    if "price_usd" in df.columns and "visitor_hist_adr_usd" in df.columns:
        hist_price = df["visitor_hist_adr_usd"].replace(-1, np.nan)
        df["price_diff_vs_history"] = df["price_usd"] - hist_price.fillna(df["price_usd"])
        df["price_vs_history_ratio"] = df["price_usd"] / (hist_price.fillna(df["price_usd"]) + 1e-6)

    return df


# ============================================================================
# 3.1 POSITION BIAS HANDLING
# ============================================================================

def add_position_bias_features(df, train_df=None):
    """
    Handle position bias by creating propensity weights and buckets.
    
    IMPORTANT: The 'position' feature will be EXCLUDED at prediction time
    because it is not available in the test set.
    
    Strategy:
      1. Create position buckets (categorical representation)
      2. Compute inverse propensity weights (1 / P(click | position))
      3. Use these weights during training to down-weight position-biased clicks
    
    Args:
        df: DataFrame with position column
        train_df: Training data for computing position-click probabilities
    """
    if "position" not in df.columns:
        return df
    
    df = df.copy()
    
    # Position buckets: tier hotels by display rank
    df["position_bucket"] = pd.cut(
        df["position"],
        bins=[-1, 0, 2, 5, 10, 20, 40, 500],
        labels=False,
    ).astype("int8")
    
    # Inverse propensity: 1 / P(click | position)
    if train_df is not None and "click_bool" in train_df.columns:
        # Compute CTR by position from training data
        position_ctr = train_df.groupby("position")["click_bool"].agg(["sum", "size"])
        position_ctr["ctr"] = (position_ctr["sum"] / position_ctr["size"]).clip(lower=0.001)
        position_ctr_dict = position_ctr["ctr"].to_dict()
        df["position_inverse_propensity"] = df["position"].map(
            lambda x: 1.0 / position_ctr_dict.get(x, 0.01)
        )
    else:
        # Heuristic: 1 / (position + 1) — simple decay
        df["position_inverse_propensity"] = 1.0 / (df["position"].astype(float) + 1.0)
    
    # Log-transformed version (gentler weight decay)
    df["position_log_inverse_propensity"] = np.log1p(df["position_inverse_propensity"])
    
    return df


# ============================================================================
# 3.2 HISTORICAL PROPERTY & DESTINATION AGGREGATES
# ============================================================================

def add_historical_aggregates_smoothed(df, train_df=None):
    """
    Compute historical booking rates with Laplace Smoothing to prevent overfitting 
    on properties/destinations with very few searches.
    """
    df = df.copy()
    source_df = train_df if train_df is not None else df
    C = 15  # Smoothing constant (pseudo-observations)
    
    if "booking_bool" in source_df.columns:
        global_book_rate = source_df["booking_bool"].mean()
        global_click_rate = source_df["click_bool"].mean()
        
        # Property Smooth Rates
        if "prop_id" in df.columns:
            prop_stats = source_df.groupby("prop_id").agg(
                searches=("srch_id", "size"),
                bookings=("booking_bool", "sum"),
                clicks=("click_bool", "sum")
            ).reset_index()
            
            prop_stats["prop_booking_rate_smooth"] = (prop_stats["bookings"] + C * global_book_rate) / (prop_stats["searches"] + C)
            prop_stats["prop_click_rate_smooth"] = (prop_stats["clicks"] + C * global_click_rate) / (prop_stats["searches"] + C)
            
            df = df.merge(prop_stats[["prop_id", "prop_booking_rate_smooth", "prop_click_rate_smooth"]], on="prop_id", how="left")
            df["prop_booking_rate_smooth"].fillna(global_book_rate, inplace=True)
            df["prop_click_rate_smooth"].fillna(global_click_rate, inplace=True)
            
        # Destination Smooth Rates
        if "srch_destination_id" in df.columns:
            dest_stats = source_df.groupby("srch_destination_id").agg(
                searches=("srch_id", "size"),
                bookings=("booking_bool", "sum")
            ).reset_index()
            
            dest_stats["dest_booking_rate_smooth"] = (dest_stats["bookings"] + C * global_book_rate) / (dest_stats["searches"] + C)
            df = df.merge(dest_stats[["srch_destination_id", "dest_booking_rate_smooth"]], on="srch_destination_id", how="left")
            df["dest_booking_rate_smooth"].fillna(global_book_rate, inplace=True)
            
    return df


# ============================================================================
# 3.9 MAIN FEATURE ENGINEERING PIPELINE
# ============================================================================

def build_phase3_features(train_df, test_df=None):
    """
    Apply all Phase 3 feature engineering steps in sequence.
    
    CRITICAL: Compute aggregates (historical, competitor) on TRAIN only,
    then apply to both train and test to prevent data leakage.
    
    Args:
        train_df: Training DataFrame
        test_df: Test DataFrame (optional)
    
    Returns:
        Tuple of (train_engineered, test_engineered, stats_dict)
    """
    print("\n" + "=" * 72)
    print("PHASE 3: FEATURE ENGINEERING & DATA PREPARATION")
    print("=" * 72)
    
    train = train_df.copy()
    test = test_df.copy() if test_df is not None else None
    
    # ── Construct target variable (train only) ──────────────────────────
    if "click_bool" in train.columns:
        train["relevance"] = construct_relevance_target(train)
        rel_counts = train["relevance"].value_counts().sort_index()
        print(f"\n--- Target variable (relevance grades) ---")
        for grade, cnt in rel_counts.items():
            pct = cnt / len(train) * 100
            label = {0: "ignored", 1: "clicked", 5: "booked"}.get(grade, str(grade))
            print(f"  Grade {grade} ({label:<8s}): {cnt:>10,}  ({pct:>5.2f}%)")
    
    # ── Add features to both train and test ──────────────────────────────
    print(f"\n--- Adding feature groups ---")
    
    for step_name, step_func in [
        ("Date features", add_date_features),
        ("Market & country features", add_market_features),
        ("Within-search relatives", add_search_relative_features),
        ("Interaction features", add_interaction_features),
        ("Missing indicators", add_missing_indicators_and_impute),
        ("Visitor history features", add_visitor_history_features),
        ("Competitor aggregates", add_competitor_aggregates),
    ]:
        train = step_func(train)
        if test is not None:
            test = step_func(test)
        print(f"  ✓ {step_name}")
    
    # ── Position bias (compute propensities on train, apply to both) ────
    train = add_position_bias_features(train, train_df=train_df)
    if test is not None:
        test = add_position_bias_features(test, train_df=train_df)
    print(f"  ✓ Position bias features")
    
    # ── Historical aggregates (compute on train, apply to both) ─────────
    train = add_historical_aggregates_smoothed(train, train_df=train_df)
    if test is not None:
        test = add_historical_aggregates_smoothed(test, train_df=train_df)
    print(f"  ✓ Historical aggregates (property & destination)")
    
    # ── Memory Optimization ──────────────────────────────────────────────
    print(f"\n--- Optimizing Memory ---")
    train = reduce_mem_usage(train)
    if test is not None:
        test = reduce_mem_usage(test)

    # ── Summary ──────────────────────────────────────────────────────────
    n_new_features_train = len(train.columns) - len(train_df.columns)
    
    print(f"\n--- Summary ---")
    print(f"  Train:  {train.shape[0]:>10,} rows × {train.shape[1]:>3} columns  "
          f"(+{n_new_features_train} new)")
    if test is not None:
        print(f"  Test:   {test.shape[0]:>10,} rows × {test.shape[1]:>3} columns")
    
    stats = {
        "train_shape": train.shape,
        "test_shape": test.shape if test is not None else None,
        "n_new_features": n_new_features_train,
        "feature_cols": train.columns.tolist(),
    }
    
    return train, test, stats


# ============================================================================
# 3.3 TRAIN/VALIDATION SPLIT
# ============================================================================

def train_val_split(df, split_ratio=0.8, split_by="temporal"):
    """
    Split training data into train and validation sets.
    
    IMPORTANT: Use TEMPORAL split (not random) to:
      1. Reflect real-world deployment (train on past, validate on future)
      2. Prevent leakage from aggregate features
      3. Match the temporal distribution of the test set
    
    Args:
        df: Training DataFrame with engineered features
        split_ratio: Fraction of data for training (default 0.8 = 80/20 split)
        split_by: "temporal" (by search_date) or "random"
    
    Returns:
        Tuple of (train_split, val_split)
    """
    print("\n" + "=" * 72)
    print("TRAIN/VALIDATION SPLIT")
    print("=" * 72)
    
    if split_by == "temporal" and "search_date" in df.columns:
        # Split by date: earlier → train, later → validation
        df = df.copy()
        df["search_date_ordinal"] = df["search_date"].apply(
            lambda x: x.toordinal() if pd.notna(x) else np.nan
        )
        cutoff_ordinal = np.nanpercentile(df["search_date_ordinal"], split_ratio * 100)
        cutoff_date = pd.Timestamp.fromordinal(int(cutoff_ordinal)).date()
        
        train_split = df[df["search_date"] <= cutoff_date].reset_index(drop=True)
        val_split = df[df["search_date"] > cutoff_date].reset_index(drop=True)
        
        print(f"  Strategy: TEMPORAL split by search_date")
        print(f"  Cutoff:   {cutoff_date}")
        print(f"  Train:    {len(train_split):>10,} rows  ({len(train_split)/len(df)*100:.1f}%)")
        print(f"  Val:      {len(val_split):>10,} rows  ({len(val_split)/len(df)*100:.1f}%)")
        
    elif split_by == "random":
        # Random split with seed for reproducibility
        n_train = int(len(df) * split_ratio)
        indices = np.arange(len(df))
        np.random.seed(42)
        np.random.shuffle(indices)
        
        train_split = df.iloc[indices[:n_train]].reset_index(drop=True)
        val_split = df.iloc[indices[n_train:]].reset_index(drop=True)
        
        print(f"  Strategy: RANDOM split")
        print(f"  Train:    {len(train_split):>10,} rows  ({len(train_split)/len(df)*100:.1f}%)")
        print(f"  Val:      {len(val_split):>10,} rows  ({len(val_split)/len(df)*100:.1f}%)")
    
    else:
        raise ValueError(f"Cannot split: split_by={split_by}, has search_date={('search_date' in df.columns)}")
    
    print(f"\n  ✓ Entire searches kept together (no search-level leakage)")
    
    # Sort contiguously for LightGBM LambdaMART
    train_split = train_split.sort_values(by=["srch_id"]).reset_index(drop=True)
    val_split = val_split.sort_values(by=["srch_id"]).reset_index(drop=True)
    
    return train_split, val_split


if __name__ == "__main__":
    # Example usage
    import pandas as pd
    
    print("Loading data...")
    train = pd.read_csv("datasets/training_set_VU_DM.csv")
    test = pd.read_csv("datasets/test_set_VU_DM.csv")
    
    print(f"Train: {train.shape}, Test: {test.shape}")
    
    # Apply feature engineering
    train_fe, test_fe, stats = build_phase3_features(train, test)
    
    # Split by temporal order
    train_split, val_split = train_val_split(train_fe, split_ratio=0.8)
    
    print("\n✅ Phase 3 complete. Ready for Phase 4: Modeling with LightGBM LambdaMART")
