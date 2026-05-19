import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Code from claude, still busy double checking the algorithms that it runs as we want

def data_validation(train, test, savefig):
    ###############################################################################
    # 1b. DATA VALIDATION — Are all values within expected ranges?
    ###############################################################################
    print("\n" + "=" * 72)
    print("1b. DATA VALIDATION — Range checks & anomaly detection")
    print("=" * 72)
    print("""
    RATIONALE: Before any analysis, we must verify that every column
    contains values consistent with the data dictionary.  Out-of-range
    values can indicate data corruption, encoding errors, or
    misunderstanding of the column semantics.  Catching these now prevents
    silent errors in feature engineering and modeling later.
    
    We check:
    • Bounded columns are within bounds (star ratings, booleans, scores)
    • Numeric columns have plausible ranges (no negative prices, etc.)
    • Categorical/ID columns have expected cardinalities
    • Date columns parse correctly
    • Logical consistency across columns (e.g. booking → click)
    """)
    
    # ── Helper: validate a column against expected range ──────────────────
    validation_issues = []  # collect all issues for summary
    
    def check_range(df, col, low, high, label="train", allow_null=True, description=""):
        """Check that all non-null values in df[col] fall in [low, high]."""
        if col not in df.columns:
            return
        series = df[col].dropna()
        below = (series < low).sum()
        above = (series > high).sum()
        total = len(series)
        if below > 0 or above > 0:
            msg = (f"  ⚠️  [{label}] {col}: {below + above:,} values out of range "
                f"[{low}, {high}]  ({below:,} below, {above:,} above)")
            print(msg)
            if description:
                print(f"       → {description}")
            validation_issues.append((label, col, below, above, total))
        else:
            print(f"  ✅  [{label}] {col}: all {total:,} non-null values in [{low}, {high}]")
    
    
    def check_values(df, col, valid_set, label="train"):
        """Check that all non-null values in df[col] are in valid_set."""
        if col not in df.columns:
            return
        series = df[col].dropna()
        invalid = ~series.isin(valid_set)
        n_invalid = invalid.sum()
        if n_invalid > 0:
            def _format_value(x):
                if isinstance(x, (float, np.floating)) and float(x).is_integer():
                    return int(x)
                return x
            bad_vals = [
                _format_value(x)
                for x in series[invalid].unique()[:10]
            ]
            msg = (f"  ⚠️  [{label}] {col}: {n_invalid:,} invalid values. "
                f"Examples: {bad_vals}")
            print(msg)
            validation_issues.append((label, col, n_invalid, 0, len(series)))
        else:
            print(f"  ✅  [{label}] {col}: all {len(series):,} values valid")
    
    
    # ── But FIRST: check for unexpected NaN values ──────────────────────────
    # The data dictionary tells us which columns CAN be null and which should not.
    # Columns where null is documented as valid:
    NULLABLE_BY_DESIGN = {
        "visitor_hist_starrating",       # null = no purchase history
        "visitor_hist_adr_usd",          # null = no purchase history
        "prop_review_score",             # null = info not available
        "prop_location_score2",          # partially available
        "srch_query_affinity_score",     # null = hotel not in any searches
        "orig_destination_distance",     # null = distance could not be calculated
        "comp1_rate", "comp1_inv", "comp1_rate_percent_diff",  # null = no competitive data
        "comp2_rate", "comp2_inv", "comp2_rate_percent_diff",
        "comp3_rate", "comp3_inv", "comp3_rate_percent_diff",
        "comp4_rate", "comp4_inv", "comp4_rate_percent_diff",
        "comp5_rate", "comp5_inv", "comp5_rate_percent_diff",
        "comp6_rate", "comp6_inv", "comp6_rate_percent_diff",
        "comp7_rate", "comp7_inv", "comp7_rate_percent_diff",
        "comp8_rate", "comp8_inv", "comp8_rate_percent_diff",
        "gross_bookings_usd",            # only present for booked rows
    }
    
    print("\n--- 1b.0  NaN / missing value validation ---")
    print("""
    RATIONALE: Some columns have documented reasons for being null (e.g.
    'visitor_hist_starrating' is null for users with no purchase history).
    But if columns that should ALWAYS be populated contain NaNs, that
    signals data corruption or pipeline issues we must understand.
    """)
    
    has_any_output_1b0 = False
    for df, label in [(train, "train"), (test, "test")]:
        unexpected_nulls = []
        expected_nulls   = []
        for col in df.columns:
            n_null = df[col].isna().sum()
            if n_null == 0:
                continue
            pct = n_null / len(df) * 100
            if col in NULLABLE_BY_DESIGN:
                expected_nulls.append((col, n_null, pct))
            else:
                unexpected_nulls.append((col, n_null, pct))
    
        if unexpected_nulls:
            has_any_output_1b0 = True
            print(f"\n  ⚠️  [{label}] UNEXPECTED NaNs (not documented as nullable):")
            for col, n, pct in sorted(unexpected_nulls, key=lambda x: -x[2]):
                print(f"       {col:<35s}  {n:>10,} NaNs  ({pct:>6.2f}%)")
                validation_issues.append((label, col, n, 0, len(df)))
        else:
            has_any_output_1b0 = True
            print(f"\n  ✅  [{label}] No unexpected NaNs — all nulls are in "
                f"documented-nullable columns")
    
        if expected_nulls:
            has_any_output_1b0 = True
            print(f"\n  ℹ️  [{label}] Expected/documented NaNs:")
            for col, n, pct in sorted(expected_nulls, key=lambda x: -x[2]):
                print(f"       {col:<35s}  {n:>10,} NaNs  ({pct:>6.2f}%)")
    
    if not has_any_output_1b0:
        print("  ✅  No NaN issues detected.")
    
    print("""
    TAKEAWAY:
    • UNEXPECTED NaNs need investigation: are they random, or clustered
        in certain searches/hotels/time periods?  This affects imputation.
    • EXPECTED NaNs carry meaning: 'null visitor history' = new user,
        'null competitor data' = no competitive info.  These should become
        binary flags (e.g. is_new_user, has_comp_data) in Phase 3.
    • A column with >50% expected NaNs (like competitor columns) is better
        summarised via aggregation than used directly.
    """)
    
    
    print("\n--- 1b.1  Boolean / binary columns ---")
    bool_cols = [
        "prop_brand_bool", "promotion_flag", "srch_saturday_night_bool",
        "random_bool", "click_bool", "booking_bool",
    ]
    for col in bool_cols:
        for df, label in [(train, "train"), (test, "test")]:
            if col in df.columns:
                check_values(df, col, {0, 1}, label)
    
    
    print("\n--- 1b.2  Star rating (integer 0–5, 0 = unknown/no stars) ---")
    for df, label in [(train, "train"), (test, "test")]:
        check_range(df, "prop_starrating", 0, 5, label,
                    description="0 means no stars / unknown per data dict")
        # Also check it's actually integer-valued
        if "prop_starrating" in df.columns:
            non_int = df["prop_starrating"].dropna()
            non_int_mask = non_int != non_int.astype(int)
            if non_int_mask.sum() > 0:
                print(f"  ⚠️  [{label}] prop_starrating has {non_int_mask.sum():,} "
                    f"non-integer values")
    
    print("\n--- 1b.3  Review score (0–5, in 0.5 increments; 0 = no reviews) ---")
    for df, label in [(train, "train"), (test, "test")]:
        check_range(df, "prop_review_score", 0, 5, label,
                    description="0 means no reviews; null means info unavailable")
        # Check 0.5 increments
        if "prop_review_score" in df.columns:
            scores = df["prop_review_score"].dropna()
            remainder = scores % 0.5
            bad_increment = (remainder > 1e-9).sum()
            if bad_increment > 0:
                examples = scores[remainder > 1e-9].unique()[:5]
                print(f"  ⚠️  [{label}] prop_review_score: {bad_increment:,} values "
                    f"not in 0.5 increments. Examples: {examples}")
            else:
                print(f"  ✅  [{label}] prop_review_score: all values in 0.5 increments")
    
    print("\n--- 1b.4  Price columns (should be > 0) ---")
    for col in ["price_usd", "gross_booking_usd", "gross_bookings_usd"]:
        for df, label in [(train, "train"), (test, "test")]:
            if col in df.columns:
                series = df[col].dropna()
                n_neg = (series < 0).sum()
                n_zero = (series == 0).sum()
                if n_neg > 0:
                    print(f"  ⚠️  [{label}] {col}: {n_neg:,} NEGATIVE values")
                    validation_issues.append((label, col, n_neg, 0, len(series)))
                elif n_zero > 0:
                    print(f"  ⚠  [{label}] {col}: {n_zero:,} zero values "
                        f"({n_zero/len(series)*100:.2f}%) — may need investigation")
                else:
                    print(f"  ✅  [{label}] {col}: all {len(series):,} values > 0")
                # Check for extreme outliers
                p99 = series.quantile(0.99)
                p999 = series.quantile(0.999)
                mx = series.max()
                print(f"       Percentiles: p50={series.median():.0f}, "
                    f"p99={p99:.0f}, p99.9={p999:.0f}, max={mx:.0f}")
    
    print("\n--- 1b.5  prop_log_historical_price (0 = not sold; else log-price) ---")
    for df, label in [(train, "train"), (test, "test")]:
        if "prop_log_historical_price" in df.columns:
            series = df["prop_log_historical_price"].dropna()
            n_neg = (series < 0).sum()
            n_zero = (series == 0).sum()
            print(f"  [{label}] prop_log_historical_price: "
                f"{n_zero:,} zeros ({n_zero/len(series)*100:.1f}%) = hotel not sold previously")
            if n_neg > 0:
                print(f"  ⚠️  [{label}] {n_neg:,} NEGATIVE values — unexpected for a log-price")
            check_range(df, "prop_log_historical_price", 0, 15, label,
                        description="log(price), so >10 would mean price > $22k/night")
    
    print("\n--- 1b.6  Location scores (non-negative expected) ---")
    for col in ["prop_location_score1", "prop_location_score2"]:
        for df, label in [(train, "train"), (test, "test")]:
            if col in df.columns:
                series = df[col].dropna()
                n_neg = (series < 0).sum()
                if n_neg > 0:
                    print(f"  ⚠️  [{label}] {col}: {n_neg:,} negative values")
                else:
                    print(f"  ✅  [{label}] {col}: range [{series.min():.2f}, {series.max():.2f}]")
    
    print("\n--- 1b.7  Search context columns ---")
    # srch_length_of_stay: should be >= 1
    for df, label in [(train, "train"), (test, "test")]:
        check_range(df, "srch_length_of_stay", 1, 60, label,
                    description=">30 nights is unusual — check if real")
    # srch_booking_window: days ahead, should be >= 0
    for df, label in [(train, "train"), (test, "test")]:
        check_range(df, "srch_booking_window", 0, 500, label,
                    description="negative = search after check-in? >365 = very far ahead")
    # srch_adults_count: >= 1
    for df, label in [(train, "train"), (test, "test")]:
        check_range(df, "srch_adults_count", 1, 9, label,
                    description="0 adults would be odd")
    # srch_children_count: >= 0
    for df, label in [(train, "train"), (test, "test")]:
        check_range(df, "srch_children_count", 0, 9, label)
    # srch_room_count: >= 1
    for df, label in [(train, "train"), (test, "test")]:
        check_range(df, "srch_room_count", 1, 9, label)
    
    print("\n--- 1b.8  Competitor columns (should be -1, 0, or +1) ---")
    for i in range(1, 9):
        col_rate = f"comp{i}_rate"
        col_inv  = f"comp{i}_inv"
        col_diff = f"comp{i}_rate_percent_diff"
        for df, label in [(train, "train"), (test, "test")]:
            if col_rate in df.columns:
                check_values(df, col_rate, {-1, 0, 1}, label)
            if col_inv in df.columns:
                check_values(df, col_inv, {0, 1}, label)
            if col_diff in df.columns:
                series = df[col_diff].dropna()
                n_neg = (series < 0).sum()
                if n_neg > 0:
                    print(f"  ⚠️  [{label}] {col_diff}: {n_neg:,} negative values "
                        f"(described as absolute %, should be >= 0)")
        break  # only print first competitor in detail; rest have same structure
    print("       (comp2–comp8 follow same structure, checked silently)")
    
    # Silently check all competitors
    for i in range(2, 9):
        for df, label in [(train, "train"), (test, "test")]:
            col_rate = f"comp{i}_rate"
            col_inv  = f"comp{i}_inv"
            if col_rate in df.columns:
                bad = df[col_rate].dropna()
                bad = bad[~bad.isin({-1, 0, 1})]
                if len(bad) > 0:
                    print(f"  ⚠️  [{label}] {col_rate}: {len(bad):,} invalid values")
            if col_inv in df.columns:
                bad = df[col_inv].dropna()
                bad = bad[~bad.isin({0, 1})]
                if len(bad) > 0:
                    print(f"  ⚠️  [{label}] {col_inv}: {len(bad):,} invalid values")
    
    print("\n--- 1b.9  srch_query_affinity_score (log-probability, should be <= 0) ---")
    for df, label in [(train, "train"), (test, "test")]:
        if "srch_query_affinity_score" in df.columns:
            series = df["srch_query_affinity_score"].dropna()
            n_pos = (series > 0).sum()
            if n_pos > 0:
                print(f"  ⚠️  [{label}] srch_query_affinity_score: {n_pos:,} POSITIVE values "
                    f"(data dict says these are log-probabilities, so should be ≤ 0)")
            else:
                print(f"  ✅  [{label}] srch_query_affinity_score: all ≤ 0 "
                    f"(range [{series.min():.2f}, {series.max():.2f}])")
    
    print("\n--- 1b.10  orig_destination_distance (should be > 0 where present) ---")
    for df, label in [(train, "train"), (test, "test")]:
        if "orig_destination_distance" in df.columns:
            series = df["orig_destination_distance"].dropna()
            n_neg = (series < 0).sum()
            n_zero = (series == 0).sum()
            if n_neg > 0 or n_zero > 0:
                print(f"  ⚠️  [{label}] orig_destination_distance: "
                    f"{n_neg:,} negative, {n_zero:,} zero")
            else:
                print(f"  ✅  [{label}] orig_destination_distance: "
                    f"range [{series.min():.1f}, {series.max():.1f}]")
    
    print("\n--- 1b.11  Position column (train only, should be >= 1) ---")
    if "position" in train.columns:
        check_range(train, "position", 1, 500, "train",
                    description="position in search results page")
        print(f"       Unique positions: {train['position'].nunique()}, "
            f"max = {train['position'].max()}")
    
    print("\n--- 1b.12  date_time parsing check ---")
    for df, label in [(train, "train"), (test, "test")]:
        if "date_time" in df.columns:
            parsed = pd.to_datetime(df["date_time"], errors="coerce")
            n_failed = parsed.isna().sum() - df["date_time"].isna().sum()
            if n_failed > 0:
                print(f"  ⚠️  [{label}] date_time: {n_failed:,} values failed to parse")
            else:
                print(f"  ✅  [{label}] date_time: all parsed successfully")
                print(f"       Range: {parsed.min()} → {parsed.max()}")
    
    print("\n--- 1b.13  Logical consistency checks ---")
    
    # Check 1: booking_bool == 1 should imply click_bool == 1
    if "booking_bool" in train.columns and "click_bool" in train.columns:
        booked_no_click = ((train["booking_bool"] == 1) & (train["click_bool"] == 0)).sum()
        if booked_no_click > 0:
            print(f"  ⚠️  {booked_no_click:,} rows where booking=1 but click=0 "
                f"(logically a booking should imply a click)")
        else:
            print(f"  ✅  All bookings have click_bool=1 (consistent)")
    
    # Check 2: at most 1 booking per search
    if "booking_bool" in train.columns:
        bookings_per_search = train.groupby("srch_id")["booking_bool"].sum()
        multi_book = (bookings_per_search > 1).sum()
        if multi_book > 0:
            print(f"  ⚠  {multi_book:,} searches with >1 booking "
                f"(max = {bookings_per_search.max()}) — unusual but possible")
        else:
            print(f"  ✅  All searches have at most 1 booking")
    
    # Check 3: gross booking value should only exist where booking_bool == 1.
    # The assignment text uses gross_booking_usd, while the provided CSV uses
    # gross_bookings_usd; support both spellings.
    gross_col = next((c for c in ["gross_booking_usd", "gross_bookings_usd"] if c in train.columns), None)
    if gross_col is not None and "booking_bool" in train.columns:
        gross_no_book = train.loc[train["booking_bool"] == 0, gross_col].notna().sum()
        if gross_no_book > 0:
            print(f"  ⚠  {gross_no_book:,} non-booked rows have {gross_col} value")
        book_no_gross = train.loc[train["booking_bool"] == 1, gross_col].isna().sum()
        if book_no_gross > 0:
            print(f"  ⚠  {book_no_gross:,} booked rows have NO {gross_col}")
    
    # Check 4: duplicate (srch_id, prop_id) — each hotel should appear once per search
    for df, label in [(train, "train"), (test, "test")]:
        n_dupes = df.duplicated(subset=["srch_id", "prop_id"], keep=False).sum()
        if n_dupes > 0:
            print(f"  ⚠️  [{label}] {n_dupes:,} duplicate (srch_id, prop_id) pairs!")
        else:
            print(f"  ✅  [{label}] No duplicate (srch_id, prop_id) pairs")
    
    # Check 5: price_usd vs prop_log_historical_price consistency
    if "price_usd" in train.columns and "prop_log_historical_price" in train.columns:
        mask = (train["prop_log_historical_price"] > 0) & (train["price_usd"] > 0)
        if mask.sum() > 0:
            hist_price = np.exp(train.loc[mask, "prop_log_historical_price"])
            ratio = train.loc[mask, "price_usd"] / hist_price
            extreme_ratio = ((ratio > 10) | (ratio < 0.1)).sum()
            print(f"  ℹ️  price_usd vs exp(prop_log_historical_price): "
                f"{extreme_ratio:,} rows with >10x or <0.1x ratio "
                f"({extreme_ratio/mask.sum()*100:.2f}%) — may indicate "
                f"different bases or outlier prices")
    
    # ── Visualise outliers and value distributions for key columns ──
    print("\n--- 1b.14  Outlier visualisation ---")
    
    outlier_cols = ["price_usd", "prop_starrating", "prop_review_score",
                    "srch_length_of_stay", "srch_booking_window",
                    "prop_log_historical_price", "orig_destination_distance"]
    outlier_cols = [c for c in outlier_cols if c in train.columns]
    
    n_plots = len(outlier_cols)
    fig, axes = plt.subplots(2, (n_plots + 1) // 2, figsize=(18, 8))
    axes = axes.flatten()
    
    for i, col in enumerate(outlier_cols):
        ax = axes[i]
        series = train[col].dropna()
        # Box plot showing median, IQR, and outliers
        bp = ax.boxplot(series.values, vert=True, patch_artist=True,
                        boxprops=dict(facecolor="#4C72B0", alpha=0.6),
                        flierprops=dict(marker=".", markersize=1, alpha=0.3))
        ax.set_title(col, fontsize=9)
        # Add text annotation with key stats
        q1, med, q3 = series.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        n_outliers = ((series < q1 - 1.5*iqr) | (series > q3 + 1.5*iqr)).sum()
        ax.set_xlabel(f"med={med:.1f}\n"
                    f"outliers={n_outliers:,} ({n_outliers/len(series)*100:.1f}%)",
                    fontsize=8)
    
    for j in range(len(outlier_cols), len(axes)):
        axes[j].set_visible(False)
    
    plt.suptitle("Boxplots — outlier detection for key numeric columns", y=1.01)
    plt.tight_layout()
    savefig("01a_outlier_boxplots")
    
    # Also create a dedicated price outlier analysis
    if "price_usd" in train.columns:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        # Left: full distribution on log scale
        train["price_usd"].clip(lower=1).apply(np.log10).hist(
            bins=80, ax=axes[0], color="#4C72B0", edgecolor="white")
        axes[0].set_title("log₁₀(price_usd) — full distribution")
        axes[0].set_xlabel("log₁₀(price)")
        # Add percentile lines
        for pct, color, ls in [(95, "orange", "--"), (99, "red", "--"), (99.9, "darkred", ":")]:
            val = np.log10(train["price_usd"].quantile(pct/100))
            axes[0].axvline(val, color=color, ls=ls,
                            label=f"p{pct}=${train['price_usd'].quantile(pct/100):.0f}")
        axes[0].legend(fontsize=9)
    
        # Right: zoom into the main mass (p1 to p99)
        p1 = train["price_usd"].quantile(0.01)
        p99 = train["price_usd"].quantile(0.99)
        train["price_usd"].clip(lower=p1, upper=p99).hist(
            bins=80, ax=axes[1], color="#4C72B0", edgecolor="white")
        axes[1].set_title(f"price_usd — clipped to p1–p99 (${p1:.0f}–${p99:.0f})")
        axes[1].set_xlabel("Price (USD)")
    
        plt.tight_layout()
        savefig("01b_price_outlier_detail")
    
    # ── Summary of all issues found ──
    print(f"\n{'─'*72}")
    if validation_issues:
        print(f"⚠️  TOTAL VALIDATION ISSUES FOUND: {len(validation_issues)}")
        for label, col, below, above, total in validation_issues:
            print(f"    [{label}] {col}: {below + above:,} / {total:,} values out of range")
    else:
        print("✅  NO VALIDATION ISSUES FOUND — all columns within expected ranges")
    print(f"{'─'*72}")
    
    print("""
    TAKEAWAY:
    • Any out-of-range values flagged above need a decision: clip, remove,
        or investigate further.
    • Logical inconsistencies (e.g. booking without click) may indicate
        data collection quirks — document them in your report.
    • Extreme price outliers should be winsorised (capped at a percentile)
        to prevent them from distorting aggregates and model training.
    • Zero values in prop_starrating and prop_review_score are NOT missing
        — they mean 'unknown' or 'no reviews'.  Treat them as a separate
        category rather than imputing.
    • Position values tell us the max list length Expedia displayed —
        useful for understanding the ranking task.
    """)
