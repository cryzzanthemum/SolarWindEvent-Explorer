"""Interpretable statistical anomaly detection baselines.

Implements:
1. Causal Rolling Median/MAD (per-parameter trailing window, default 27 days / 648 h).
2. Global Robust Modified Z-Score (fit strictly on Train 2009-2016).
3. Classical Z-Score (Mean/SD on raw physical units, fit strictly on Train 2009-2016)
   to demonstrate sensitivity to skewness and heavy tails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


TRANSFORMED_COLS = {
    "v_sw": "v_sw",
    "n_p": "log10_n_p",
    "t_p": "log10_t_p",
    "b_mag": "log10_b_mag",
    "b_z_gsm": "b_z_gsm",
}

RAW_COLS = {
    "v_sw": "v_sw",
    "n_p": "n_p",
    "t_p": "t_p",
    "b_mag": "b_mag",
    "b_z_gsm": "b_z_gsm",
}


def compute_rolling_mad_score(
    df: pd.DataFrame,
    window_hours: int = 648,
    mad_scale: float = 1.4826,
    train_mask: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Compute strictly causal rolling robust z-score max across the 5 core parameters.

    Returns (composite_score, dominant_parameter_name).
    """
    min_p = max(24, int(window_hours * 0.5))
    if train_mask is None and "split" in df.columns:
        cand = df["split"] == "train"
        if cand.any():
            train_mask = cand

    z_mat = pd.DataFrame(index=df.index)
    for pname, col in TRANSFORMED_COLS.items():
        if window_hours == 648 and f"rz27d_{pname}" in df.columns:
            z_mat[pname] = df[f"rz27d_{pname}"].abs()
        else:
            s = df[col]
            med = s.rolling(window_hours, min_periods=min_p).median()
            mad = (s - med).abs().rolling(window_hours, min_periods=min_p).median()
            ref_s = s.loc[train_mask] if train_mask is not None else s
            iqr = float(ref_s.quantile(0.75) - ref_s.quantile(0.25))
            denom = np.maximum(mad * mad_scale, max(1e-6, 0.02 * iqr))
            z_mat[pname] = ((s - med) / denom).abs()

    valid = df["core5_complete"] & z_mat.notna().all(axis=1)
    score = z_mat.max(axis=1).where(valid, np.nan)
    dominant = pd.Series(None, index=df.index, dtype="object")
    if valid.any():
        dominant.loc[valid] = z_mat.loc[valid].idxmax(axis=1)
    return score, dominant


def fit_and_score_global_robust(
    df: pd.DataFrame, train_mask: pd.Series, mad_scale: float = 1.4826
) -> tuple[pd.Series, dict[str, dict[str, float]]]:
    """Fit global median/MAD strictly on train_mask and score all rows."""
    params: dict[str, dict[str, float]] = {}
    z_mat = pd.DataFrame(index=df.index)
    for pname, col in TRANSFORMED_COLS.items():
        s_train = df.loc[train_mask, col].dropna()
        med = float(s_train.median())
        mad = float((s_train - med).abs().median())
        denom = max(mad * mad_scale, 1e-6)
        params[pname] = {"median": round(med, 5), "mad": round(mad, 5)}
        z_mat[pname] = ((df[col] - med) / denom).abs()

    valid = df["core5_complete"] & z_mat.notna().all(axis=1)
    score = z_mat.max(axis=1).where(valid, np.nan)
    return score, params


def fit_and_score_classical_zscore(
    df: pd.DataFrame, train_mask: pd.Series
) -> tuple[pd.Series, dict[str, dict[str, float]]]:
    """Fit classical mean/SD on raw physical units strictly on train_mask and score all rows."""
    params: dict[str, dict[str, float]] = {}
    z_mat = pd.DataFrame(index=df.index)
    for pname, col in RAW_COLS.items():
        s_train = df.loc[train_mask, col].dropna()
        mu = float(s_train.mean())
        sd = float(s_train.std(ddof=1))
        params[pname] = {"mean": round(mu, 4), "std": round(sd, 4)}
        z_mat[pname] = ((df[col] - mu) / max(sd, 1e-6)).abs()

    valid = df["core5_complete"] & z_mat.notna().all(axis=1)
    score = z_mat.max(axis=1).where(valid, np.nan)
    return score, params
