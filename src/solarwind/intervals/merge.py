"""Convert hourly boolean anomaly flags into continuous anomalous intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd


def flags_to_intervals(
    df: pd.DataFrame,
    flag_col: str,
    score_col: str,
    min_duration_hours: int = 3,
    max_gap_bridge_hours: int = 3,
    detector_name: str | None = None,
) -> pd.DataFrame:
    """Merge point-level boolean flags into continuous UTC intervals.

    Parameters
    ----------
    df : pd.DataFrame
        Must be sorted by ``timestamp_utc`` at 1-hour cadence.
    flag_col : str
        Boolean column indicating flagged hours (NaN treated as False).
    score_col : str
        Continuous anomaly score column for peak/median reporting.
    min_duration_hours : int
        Minimum bridged span (inclusive hours) to retain an interval. Because gap
        bridging is applied before duration filtering, two flagged hours separated
        by a bridged gap of 1..max_gap_bridge_hours form a valid interval of span
        >= min_duration_hours (with flagged_hours >= 2).
    max_gap_bridge_hours : int
        Maximum unflagged gap (hours) between consecutive flagged hours to bridge.
    """
    flagged = df[flag_col].fillna(False).to_numpy(dtype=bool)
    ts = df["timestamp_utc"].to_numpy()
    if not flagged.any():
        return pd.DataFrame(
            columns=[
                "detector",
                "interval_idx",
                "start_utc",
                "end_utc",
                "duration_hours",
                "flagged_hours",
                "peak_score",
                "median_score",
                "split",
            ]
        )

    idx_flagged = np.where(flagged)[0]
    # Split into contiguous clusters where consecutive flagged indices differ by > (max_gap_bridge_hours + 1)
    breaks = np.where(np.diff(idx_flagged) > (max_gap_bridge_hours + 1))[0] + 1
    clusters = np.split(idx_flagged, breaks)

    rows = []
    det_label = detector_name or flag_col
    ev_num = 0
    for cl in clusters:
        i_start = int(cl[0])
        i_end = int(cl[-1])
        duration_h = i_end - i_start + 1
        if duration_h < min_duration_hours:
            continue
        ev_num += 1
        sub = df.iloc[i_start : i_end + 1]
        scores = sub[score_col].dropna()
        rows.append(
            {
                "detector": det_label,
                "interval_idx": ev_num,
                "start_utc": pd.Timestamp(ts[i_start]).tz_localize("UTC")
                if pd.Timestamp(ts[i_start]).tzinfo is None
                else pd.Timestamp(ts[i_start]),
                "end_utc": pd.Timestamp(ts[i_end]).tz_localize("UTC")
                if pd.Timestamp(ts[i_end]).tzinfo is None
                else pd.Timestamp(ts[i_end]),
                "duration_hours": int(duration_h),
                "flagged_hours": int(len(cl)),
                "peak_score": float(scores.max()) if len(scores) else np.nan,
                "median_score": float(scores.median()) if len(scores) else np.nan,
                "split": str(sub["split"].mode().iloc[0]),
            }
        )

    return pd.DataFrame(rows)
