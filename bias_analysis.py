"""
=============================================================================
PHASE 6: BIAS DETECTION & MITIGATION — Expedia Hotel Ranker
VU Data Mining Techniques 2026, Assignment 2 · Group 145
=============================================================================

PURPOSE
-------
Per-segment fairness analysis for the trained LambdaMART ranker.

Pipeline:
  1. define_segments       — assign each row to family / business / leisure
  2. compute_segment_ndcg  — per-segment NDCG@5
  3. compute_fairness_metrics — max gap, parity ratio across segments
  4. compute_reweighting_weights — sample weights for mitigation retrain
  5. run_full_bias_analysis — single-call interface that returns a summary table

SEGMENT DEFINITION (chosen bias axis: trip type)
------------------------------------------------
Trip type strongly shapes which hotel attributes matter:
  - family travellers care about room counts, family amenities, child age
  - business travellers care about proximity, fast WiFi, one-night turnaround
  - leisure travellers (couples, groups) care about price, reviews, location

A single LambdaMART trained on all queries may rank well for the majority
segment but underserve smaller ones. We measure this gap and apply sample
re-weighting as the mitigation strategy.

MITIGATION
----------
Sample re-weighting during training (pre-processing). We upweight queries
from the under-served segment so the LambdaMART loss assigns them larger
gradients. Counter to in-processing constraints, this requires no change
to the model architecture or LightGBM internals.

Trade-off (reported in the table):
  - per-segment NDCG: under-served segment improves
  - overall NDCG: small drop (re-weighting trades majority-segment fit for
    minority-segment fit)
=============================================================================
"""

from typing import Callable, Dict, List

import numpy as np
import pandas as pd


# ============================================================================
# 6.1  SEGMENT DEFINITION
# ============================================================================

def define_segments(df: pd.DataFrame) -> Dict[str, pd.Series]:
    """
    Assign each row in `df` to exactly one of three trip-type segments.

    Returns a dict {segment_name: boolean Series}. The masks are mutually
    exclusive and cover every row.

    Definitions:
      family   = srch_children_count > 0
      business = is_business_trip == 1   (1 adult, 0 children, no Saturday
                 night, length_of_stay <= 2 — already constructed in Phase 3)
      leisure  = neither family nor business

    Note on srch_id consistency: every row inside a given srch_id shares the
    same children-count, adults-count, length-of-stay, etc., so each search
    belongs to exactly one segment.
    """
    children = df.get("srch_children_count", pd.Series(0, index=df.index)).fillna(0)
    is_business = df.get("is_business_trip", pd.Series(0, index=df.index)).fillna(0)

    family   = (children > 0).astype(bool)
    business = (is_business == 1).astype(bool)
    leisure  = ~family & ~business

    return {
        "family":   family,
        "business": business,
        "leisure":  leisure,
    }


# ============================================================================
# 6.2  PER-SEGMENT NDCG
# ============================================================================

def compute_segment_ndcg(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    srch_ids: np.ndarray,
    segments: Dict[str, pd.Series],
    ndcg_at_k: Callable,
    k: int = 5,
) -> Dict[str, Dict]:
    """
    Compute NDCG@k for each segment.

    A query (srch_id) is assigned to a segment using the first row's segment
    label. All rows of a search share the same trip-type features, so this
    is unambiguous.

    Returns:
        {segment_name: {"ndcg": float, "n_queries": int, "n_rows": int}}
    """
    df = pd.DataFrame({"srch_id": srch_ids, "y_true": y_true, "y_pred": y_pred})

    # Attach segment labels per row (will collapse to query level below)
    for name, mask in segments.items():
        df[f"_seg_{name}"] = mask.values if hasattr(mask, "values") else np.asarray(mask)

    results = {}
    for name in segments.keys():
        # First-row segment label per srch_id (constant within srch_id by construction)
        per_query_in_seg = df.groupby("srch_id", sort=False)[f"_seg_{name}"].first()
        target_srch_ids  = set(per_query_in_seg[per_query_in_seg].index)

        if not target_srch_ids:
            results[name] = {"ndcg": 0.0, "n_queries": 0, "n_rows": 0}
            continue

        sub = df[df["srch_id"].isin(target_srch_ids)]
        ndcg, _ = ndcg_at_k(
            sub["y_true"].values, sub["y_pred"].values, sub["srch_id"].values, k=k
        )
        results[name] = {
            "ndcg":      float(ndcg),
            "n_queries": int(sub["srch_id"].nunique()),
            "n_rows":    int(len(sub)),
        }
    return results


# ============================================================================
# 6.3  FAIRNESS METRICS
# ============================================================================

def compute_fairness_metrics(segment_results: Dict[str, Dict]) -> Dict:
    """
    Summarise inter-segment NDCG disparities.

    max_gap       : max - min NDCG across segments. Direct disparity measure.
    parity_ratio  : min / max NDCG. 1.0 = perfectly equal across segments.
    max_segment   : best-performing segment (potential reference group).
    min_segment   : worst-performing segment (mitigation target).

    Reference: Beutel et al. 2019 ("Fairness in Recommendation Ranking
    through Pairwise Comparisons") frames LTR fairness as cross-group
    pairwise accuracy parity; the simpler NDCG-gap measure used here is
    consistent with that framing at the metric level.
    """
    if not segment_results:
        return {"max_gap": 0.0, "parity_ratio": 1.0, "max_segment": None, "min_segment": None}

    ndcgs = {name: r["ndcg"] for name, r in segment_results.items() if r["n_queries"] > 0}
    if not ndcgs:
        return {"max_gap": 0.0, "parity_ratio": 1.0, "max_segment": None, "min_segment": None}

    max_segment = max(ndcgs, key=ndcgs.get)
    min_segment = min(ndcgs, key=ndcgs.get)
    max_ndcg    = ndcgs[max_segment]
    min_ndcg    = ndcgs[min_segment]
    return {
        "max_gap":      float(max_ndcg - min_ndcg),
        "parity_ratio": float(min_ndcg / max_ndcg) if max_ndcg > 0 else 0.0,
        "max_segment":  max_segment,
        "min_segment":  min_segment,
    }


# ============================================================================
# 6.4  MITIGATION — SAMPLE REWEIGHTING
# ============================================================================

def compute_reweighting_weights(
    df: pd.DataFrame,
    segments: Dict[str, pd.Series],
    underserved_segment: str,
    boost: float = 2.0,
) -> np.ndarray:
    """
    Build per-row weights for LambdaMART training.

    Rows belonging to the underserved segment get `boost`× weight; all other
    rows get 1.0. This is the simplest pre-processing mitigation: it asks the
    model to invest more capacity in fitting the segment it currently ranks
    poorly.

    Note: applied at the ROW level. LambdaMART's pairwise loss inside
    `lgb.Dataset(weight=...)` will then weight each row's contribution to
    the lambda gradient. Within a single srch_id all rows share the same
    segment, so the entire query is up-weighted coherently.
    """
    n = len(df)
    weights = np.ones(n, dtype="float32")

    if underserved_segment not in segments:
        return weights

    mask = segments[underserved_segment]
    mask_arr = mask.values if hasattr(mask, "values") else np.asarray(mask)
    weights[mask_arr] = boost
    return weights


# ============================================================================
# 6.5  CONVENIENCE: FULL ANALYSIS
# ============================================================================

def run_full_bias_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    srch_ids: np.ndarray,
    df: pd.DataFrame,
    ndcg_at_k: Callable,
    k: int = 5,
    label: str = "model",
) -> Dict:
    """
    Single-call interface used by the notebook.

    Returns a dict with:
      - summary       : DataFrame with one row per segment (NDCG@k, n_queries, share)
      - overall_ndcg  : NDCG@k across all queries
      - fairness      : output of compute_fairness_metrics
      - segments      : the per-row segment masks
      - segment_ndcg  : the raw per-segment NDCG dict
    """
    segments    = define_segments(df)
    seg_results = compute_segment_ndcg(y_true, y_pred, srch_ids, segments, ndcg_at_k, k=k)
    fairness    = compute_fairness_metrics(seg_results)
    overall_ndcg, _ = ndcg_at_k(y_true, y_pred, srch_ids, k=k)

    rows = []
    for name, r in seg_results.items():
        rows.append({
            "segment":    name,
            "n_queries":  r["n_queries"],
            "n_rows":     r["n_rows"],
            f"ndcg@{k}":  r["ndcg"],
        })
    summary = pd.DataFrame(rows)
    total_q = summary["n_queries"].sum()
    summary["pct_queries"] = (summary["n_queries"] / total_q * 100).round(2) if total_q > 0 else 0.0

    return {
        "label":         label,
        "summary":       summary,
        "overall_ndcg":  float(overall_ndcg),
        "fairness":      fairness,
        "segments":      segments,
        "segment_ndcg":  seg_results,
    }


# ============================================================================
# 6.6  PRESENTATION HELPER — BEFORE / AFTER TABLE
# ============================================================================

def format_comparison(before: Dict, after: Dict, k: int = 5) -> pd.DataFrame:
    """
    Produce a single comparison table (segments x [before, after, delta])
    suitable for the report.
    """
    key = f"ndcg@{k}"
    b = before["summary"].set_index("segment")[key]
    a = after["summary"].set_index("segment")[key]

    table = pd.concat(
        [b.rename("before_ndcg"), a.rename("after_ndcg")], axis=1
    )
    table["delta"] = table["after_ndcg"] - table["before_ndcg"]

    # Overall row
    overall_row = pd.DataFrame({
        "before_ndcg": [before["overall_ndcg"]],
        "after_ndcg":  [after["overall_ndcg"]],
        "delta":       [after["overall_ndcg"] - before["overall_ndcg"]],
    }, index=["OVERALL"])
    table = pd.concat([table, overall_row])

    # Fairness metrics row
    fairness_row = pd.DataFrame({
        "before_ndcg": [before["fairness"]["max_gap"]],
        "after_ndcg":  [after["fairness"]["max_gap"]],
        "delta":       [after["fairness"]["max_gap"] - before["fairness"]["max_gap"]],
    }, index=["MAX_GAP"])
    table = pd.concat([table, fairness_row])

    parity_row = pd.DataFrame({
        "before_ndcg": [before["fairness"]["parity_ratio"]],
        "after_ndcg":  [after["fairness"]["parity_ratio"]],
        "delta":       [after["fairness"]["parity_ratio"] - before["fairness"]["parity_ratio"]],
    }, index=["PARITY_RATIO"])
    table = pd.concat([table, parity_row])

    return table.round(4)


if __name__ == "__main__":
    print("bias_analysis.py — see docstring for usage.")
