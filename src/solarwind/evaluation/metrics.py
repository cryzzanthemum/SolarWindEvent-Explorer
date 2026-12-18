"""Event-level catalogue matching, interval quality, and detector agreement metrics.

Explicitly treats uncatalogued intervals as 'unmatched/unknown' rather than
verified false positives, because reference catalogues are incomplete and use
differing physical boundary definitions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def match_intervals_to_catalogue(
    det_intervals: pd.DataFrame,
    cat_intervals: pd.DataFrame,
    tolerance_hours: float = 12.0,
    period_years: float = 1.0,
    flagged_hours: int = 0,
    valid_hours: int = 1,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """One-to-one greedy temporal matching between detected intervals and catalogue events.

    A detected interval [ds, de] and catalogue interval [cs, ce] are eligible to match
    if their intervals overlap after expanding the catalogue window by ±tolerance_hours.
    Candidate pairs are ranked by (overlap_hours DESC, abs_onset_diff_hours ASC).
    """
    n_det = int(len(det_intervals))
    n_cat = int(len(cat_intervals))
    tol = pd.Timedelta(hours=tolerance_hours)

    if n_det == 0 or n_cat == 0:
        summary = {
            "n_detected": n_det,
            "n_catalogue": n_cat,
            "n_matched": 0,
            "event_recall": 0.0,
            "catalogue_match_rate": 0.0,
            "event_f1_proxy": 0.0,
            "unmatched_per_year": round(n_det / max(period_years, 1e-6), 2),
            "flagged_hours": int(flagged_hours),
            "flagged_pct": round(100.0 * flagged_hours / max(valid_hours, 1), 3),
            "flagged_hours_per_year": round(flagged_hours / max(period_years, 1e-6), 1),
            "median_iou": np.nan,
            "median_onset_error_h": np.nan,
        }
        return summary, pd.DataFrame()

    det = det_intervals.reset_index(drop=True)
    cat = cat_intervals.reset_index(drop=True)

    candidates: list[tuple[float, float, int, int, float, float]] = []
    for i, drow in det.iterrows():
        ds, de = drow["start_utc"], drow["end_utc"]
        for j, crow in cat.iterrows():
            cs, ce = crow["start_utc"], crow["end_utc"]
            if de >= (cs - tol) and ds <= (ce + tol):
                ov_start = max(ds, cs)
                ov_end = min(de, ce)
                overlap_h = max(0.0, (ov_end - ov_start).total_seconds() / 3600.0)
                union_start = min(ds, cs)
                union_end = max(de, ce)
                union_h = max(1.0, (union_end - union_start).total_seconds() / 3600.0)
                iou = overlap_h / union_h
                onset_err_h = (ds - cs).total_seconds() / 3600.0
                # Rank by highest overlap first, then smallest |onset_err|
                candidates.append((-overlap_h, abs(onset_err_h), int(i), int(j), iou, onset_err_h))

    candidates.sort()
    used_det: set[int] = set()
    used_cat: set[int] = set()
    matched_rows = []

    for neg_ov, _, i, j, iou, onset_err_h in candidates:
        if i in used_det or j in used_cat:
            continue
        used_det.add(i)
        used_cat.add(j)
        matched_rows.append(
            {
                "det_idx": i,
                "cat_idx": j,
                "catalog_id": cat.loc[j, "catalog_id"],
                "event_type": cat.loc[j, "event_type"],
                "source": cat.loc[j, "source"],
                "overlap_hours": round(-neg_ov, 2),
                "iou": round(iou, 4),
                "onset_error_h": round(onset_err_h, 2),
            }
        )

    n_matched = len(matched_rows)
    recall = n_matched / n_cat if n_cat > 0 else 0.0
    match_rate = n_matched / n_det if n_det > 0 else 0.0
    f1_proxy = (2 * recall * match_rate / (recall + match_rate)) if (recall + match_rate) > 0 else 0.0
    match_df = pd.DataFrame(matched_rows)

    summary = {
        "n_detected": n_det,
        "n_catalogue": n_cat,
        "n_matched": n_matched,
        "event_recall": round(recall, 4),
        "catalogue_match_rate": round(match_rate, 4),
        "event_f1_proxy": round(f1_proxy, 4),
        "unmatched_per_year": round((n_det - n_matched) / max(period_years, 1e-6), 2),
        "flagged_hours": int(flagged_hours),
        "flagged_pct": round(100.0 * flagged_hours / max(valid_hours, 1), 3),
        "flagged_hours_per_year": round(flagged_hours / max(period_years, 1e-6), 1),
        "median_iou": round(float(match_df["iou"].median()), 4) if n_matched else np.nan,
        "median_onset_error_h": round(float(match_df["onset_error_h"].median()), 2) if n_matched else np.nan,
    }
    return summary, match_df


def compute_point_agreement_matrix(df: pd.DataFrame, flag_cols: dict[str, str]) -> pd.DataFrame:
    """Compute pairwise Jaccard similarity across point-level detector boolean flags."""
    names = list(flag_cols.keys())
    mat = pd.DataFrame(index=names, columns=names, dtype=float)
    for n1 in names:
        a = df[flag_cols[n1]].fillna(False).to_numpy(dtype=bool)
        for n2 in names:
            b = df[flag_cols[n2]].fillna(False).to_numpy(dtype=bool)
            union = int((a | b).sum())
            inter = int((a & b).sum())
            mat.loc[n1, n2] = round(inter / union, 4) if union > 0 else 0.0
    return mat
